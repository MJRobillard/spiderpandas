"""How much spiderpandas costs to install, start and hold, before any speed.

Measured, each in a fresh process so that one measurement cannot warm the
next:

* **install**: on-disk size of spiderpandas and each dependency;
* **import**: seconds to ``import spiderpandas``, and to load the numba engine;
* **cold start**: the first query in a fresh process, with numba's on-disk
  cache empty (kernels compile) and populated (kernels load);
* **graph**: memory to build and hold a graph from an edge list already in a
  pandas DataFrame: the peak and retained bytes of allocations Python can see
  (numpy reports its buffers), the resident-memory growth, and what each part
  of the graph holds; with igraph built from the same edges for comparison;
* **query**: extra memory of the first query (which sets up the graph's
  reusable search workspace) and of later ones, for 1,000 candidates and for
  every node.

Usage::

    uv run --group bench python benchmarks/bench_footprint.py \\
        data/livejournal/soc-LiveJournal1.txt.gz --csv benchmarks/results/footprint.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PAGE = os.sysconf("SC_PAGE_SIZE")
MB = 1 << 20


def rss() -> int:
    """Resident memory of this process, in bytes."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def package_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.origin is not None, name
    return Path(spec.origin).parent


# ---------------------------------------------------------------- children


def child_import(engine: bool) -> dict[str, Any]:
    start = time.perf_counter()
    import spiderpandas  # noqa: F401

    imported = time.perf_counter() - start
    if engine:
        from spiderpandas._engines import get_engine

        get_engine("numba")
    return {"import_s": imported, "total_s": time.perf_counter() - start}


def child_first_query() -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    import spiderpandas as spd

    rng = np.random.default_rng(0)
    edges = pd.DataFrame(rng.integers(0, 20_000, (200_000, 2)), columns=["src", "dst"])
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(20_000)}))
    anchors = np.zeros(g.n_nodes, dtype=bool)
    anchors[:20] = True
    timings = {}
    for name, query in (
        ("has_within", lambda: g.has_within(anchors, 3, candidates=g.ids[:1_000])),
        ("distance_to", lambda: g.distance_to(anchors, max_hops=3)),
        ("prepared", lambda: g.prepare_anchors(anchors).has_within(3, candidates=g.ids[:1_000])),
    ):
        start = time.perf_counter()
        query()
        timings[name + "_s"] = time.perf_counter() - start
    return timings


def read_edges(path: str):  # type: ignore[no-untyped-def]
    import numpy as np
    import pandas as pd

    edges = pd.read_csv(
        path, sep=r"\s+", header=None, names=["src", "dst"], dtype=np.int64, comment="#"
    )
    return edges[edges.src != edges.dst].reset_index(drop=True)


def child_graph(path: str) -> dict[str, Any]:
    import gc
    import tracemalloc

    import numpy as np
    import pandas as pd

    import spiderpandas as spd

    edges = read_edges(path)
    nodes = pd.DataFrame({"id": np.arange(int(edges.values.max()) + 1)})
    gc.collect()
    rss_before = rss()
    tracemalloc.start()
    g = spd.Graph.from_pandas(edges, nodes)
    gc.collect()
    retained, peak = tracemalloc.get_traced_memory()
    rss_after = rss()

    def csr_bytes(m) -> int:  # type: ignore[no-untyped-def]
        return int(m.indptr.nbytes + m.indices.nbytes + m.data.nbytes)

    parts = {
        "out_csr": csr_bytes(g.out_csr),
        "in_csr": csr_bytes(g.in_csr),
        "csr_values_only": int(g.out_csr.data.nbytes + g.in_csr.data.nbytes),
        "ids": int(g.ids.memory_usage(deep=True)),
        "nodes": int(g.nodes.memory_usage(deep=True).sum()),
    }
    dtypes = {
        "indptr": str(g.out_csr.indptr.dtype),
        "indices": str(g.out_csr.indices.dtype),
        "values": str(g.out_csr.data.dtype),
    }
    result: dict[str, Any] = {
        "n_nodes": g.n_nodes,
        "n_entries": int(g.out_csr.nnz),
        "edges_frame_bytes": int(edges.memory_usage(deep=True).sum()),
        "build_peak_bytes": peak,
        "build_retained_bytes": retained,
        "build_rss_growth_bytes": rss_after - rss_before,
        "parts": parts,
        "dtypes": dtypes,
    }

    # Queries: the first sets up the reusable workspace, later ones should not grow.
    rng = np.random.default_rng(0)
    anchors = np.zeros(g.n_nodes, dtype=bool)
    anchors[rng.choice(g.n_nodes, g.n_nodes // 1000, replace=False)] = True
    candidates = g.ids[np.sort(rng.choice(g.n_nodes, 1_000, replace=False))]
    for name, query in (
        ("query_1k", lambda: g.has_within(anchors, 3, candidates=candidates)),
        ("query_all", lambda: g.has_within(anchors, 3)),
    ):
        for attempt in ("first", "later"):
            gc.collect()
            base, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            out = query()
            current, qpeak = tracemalloc.get_traced_memory()
            result[f"{name}_{attempt}_peak_bytes"] = qpeak - base
            result[f"{name}_{attempt}_kept_bytes"] = (
                current - base - int(out.memory_usage(deep=True))
            )
            result[f"{name}_result_bytes"] = int(out.memory_usage(deep=True))
            del out
    tracemalloc.stop()
    return result


def child_igraph(path: str) -> dict[str, Any]:
    import gc

    import igraph as ig

    edges = read_edges(path)
    n = int(edges.values.max()) + 1
    pairs = edges.to_numpy()
    gc.collect()
    before = rss()
    graph = ig.Graph(n=n, edges=pairs, directed=True)
    gc.collect()
    after = rss()
    return {"build_rss_growth_bytes": after - before, "n_edges": graph.ecount()}


CHILDREN = {
    "import": lambda a: child_import(engine=False),
    "import_engine": lambda a: child_import(engine=True),
    "first_query": lambda a: child_first_query(),
    "graph": lambda a: child_graph(a.edges),
    "igraph": lambda a: child_igraph(a.edges),
}


def run_child(kind: str, edges: str | None, env: dict[str, str] | None = None) -> dict[str, Any]:
    args = [sys.executable, __file__, "--child", kind] + ([edges] if edges else [])
    out = subprocess.run(
        args, capture_output=True, text=True, check=True, env={**os.environ, **(env or {})}
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


# ----------------------------------------------------------------- parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", nargs="?")
    parser.add_argument("--child", choices=sorted(CHILDREN))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(CHILDREN[args.child](args)))
        return
    if args.edges is None or args.csv is None:
        parser.error("an edge list and --csv are required")

    rows: list[tuple[str, str, float, str]] = []

    def record(group: str, item: str, value: float, unit: str) -> None:
        rows.append((group, item, value, unit))
        print(f"{group:<12} {item:<44} {value:>12,.2f} {unit}", flush=True)

    for name in ("spiderpandas", "numpy", "scipy", "pandas", "numba", "llvmlite"):
        record("install", name, tree_bytes(package_dir(name)) / MB, "MB")

    for kind, label in (("import", "import spiderpandas"), ("import_engine", "+ numba engine")):
        times = sorted(run_child(kind, None)["total_s"] for _ in range(args.runs))
        record("import", label + " (median)", times[len(times) // 2], "s")

    with tempfile.TemporaryDirectory() as cache:
        env = {"NUMBA_CACHE_DIR": cache}
        for state in ("empty cache", "warm cache"):
            for name, seconds in run_child("first_query", None, env).items():
                record("cold start", f"{name[:-2]}, {state}", seconds, "s")

    graph = run_child("graph", args.edges)
    record("graph", f"nodes ({graph['n_nodes']:,})", graph["n_nodes"], "")
    record(
        "graph", f"adjacency entries per direction ({graph['n_entries']:,})", graph["n_entries"], ""
    )
    record("graph", "edge list DataFrame it is built from", graph["edges_frame_bytes"] / MB, "MB")
    record("graph", "build: peak allocations", graph["build_peak_bytes"] / MB, "MB")
    record("graph", "build: retained allocations", graph["build_retained_bytes"] / MB, "MB")
    record("graph", "build: resident memory growth", graph["build_rss_growth_bytes"] / MB, "MB")
    for part, size in graph["parts"].items():
        record("graph part", part, size / MB, "MB")
    record(
        "graph part", "dtypes " + ", ".join(f"{k} {v}" for k, v in graph["dtypes"].items()), 0, ""
    )
    for name in ("query_1k", "query_all"):
        for attempt in ("first", "later"):
            record(
                "query", f"{name} {attempt}: peak", graph[f"{name}_{attempt}_peak_bytes"] / MB, "MB"
            )
            record(
                "query", f"{name} {attempt}: kept", graph[f"{name}_{attempt}_kept_bytes"] / MB, "MB"
            )
        record("query", f"{name}: result Series", graph[f"{name}_result_bytes"] / MB, "MB")

    try:
        ig = run_child("igraph", args.edges)
        record("igraph", "build: resident memory growth", ig["build_rss_growth_bytes"] / MB, "MB")
    except subprocess.CalledProcessError as error:
        print("igraph skipped:", error.stderr.strip().splitlines()[-1])

    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "item", "value", "unit"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
