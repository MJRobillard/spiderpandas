"""Speed of spiderpandas against the strongest competing route, across graph shapes and
anchor placements, at 1M nodes / 10M edges.

* two graph shapes (power-law and Erdos-Renyi);
* three anchor placements: ``uniform``, ``hubs`` (degree-proportional) and ``clustered``
  (a BFS ball around a random node, the worst case for "the rare class is spread out");
* several random seeds per cell, with the speedup reported as median [min-max];
  each cell's speedups are also printed as it finishes;
* only each library's best route is kept. The subset workload is compared with
  per-candidate searches (igraph, scipy) and with whole-graph reach followed by a slice
  of the candidates, so the baseline is the fastest thing a user could write.

Each distinct search is timed once and reused where two workloads share it (the
"then slice" routes are the whole-graph reach time). networkx and rustworkx are left
out; they were never the fastest competitor in earlier runs. Every competitor's answer
must equal spiderpandas'; speed is printed, never asserted. igraph/networkit
super-source setup is excluded from query time, which favors the competitors.

This is slow (minutes) at full size. Override with ``SPIDERPANDAS_SPEED_NODES`` and
``SPIDERPANDAS_SPEED_EDGES``. Run:
``uv run pytest tests/test_random_graph_speed.py``
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))

pytest.importorskip("igraph")
pytest.importorskip("networkit")
pytest.importorskip("scipy")

from scipy.sparse.csgraph import dijkstra  # noqa: E402

import spiderpandas as spd  # noqa: E402
from bench_direction import choose_anchors  # noqa: E402
from bench_libraries import Libraries, best_of, best_of_query  # noqa: E402
from bench_load import power_law_edges  # noqa: E402

N = int(os.environ.get("SPIDERPANDAS_SPEED_NODES", 1_000_000))
M = int(os.environ.get("SPIDERPANDAS_SPEED_EDGES", 10_000_000))
SHAPES = ["power-law", "erdos-renyi"]
PLACEMENTS = ["uniform", "hubs", "clustered"]
PREVALENCES = [0.001, 0.01]
SEEDS = [0, 1, 2]
N_CANDIDATES = 1_000
REPEAT = 3


def make_edges(shape: str) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    if shape == "power-law":
        return power_law_edges(N, M, 2.5, rng)
    return pd.DataFrame({"src": rng.integers(0, N, M), "dst": rng.integers(0, N, M)})


def scipy_per_candidate(forward, anchors, candidates, k, chunk=20) -> np.ndarray:
    """A user's forward route: one depth-limited search per candidate, in chunks."""
    anchor_idx = np.flatnonzero(anchors)
    out = np.empty(len(candidates), dtype=bool)
    for i in range(0, len(candidates), chunk):
        d = dijkstra(
            forward, directed=True, indices=candidates[i : i + chunk], unweighted=True, limit=k
        )
        out[i : i + chunk] = np.isfinite(d[:, anchor_idx]).any(axis=1)
    return out


def measure(g, libs, forward, anchors, candidates, cell) -> list[dict]:
    n = g.n_nodes
    candidate_mask = np.zeros(n, dtype=bool)
    candidate_mask[candidates] = True
    rows: list[dict] = []

    def record(workload: str, library: str, seconds: float) -> None:
        rows.append({**cell, "workload": workload, "library": library, "ms": seconds * 1e3})

    k = 3
    # --- whole-graph reach, k=3; each search is timed once and reused for the slice routes
    truth, t_spd = best_of(lambda: g.has_within(anchors, k).to_numpy(), REPEAT)
    record("reach k=3", "spiderpandas", t_spd)

    within, t_ig_super, _ = best_of_query(lambda: libs.igraph_reach(anchors, k), 1)
    assert np.array_equal(within, truth)
    within, t_ig_anchor = best_of(lambda: libs.igraph_reach_per_anchor(anchors, k), REPEAT)
    assert np.array_equal(within, truth)
    dist, t_nk, _ = best_of_query(lambda: libs.networkit_distance(anchors), 1)
    assert np.array_equal((dist >= 0) & (dist <= k), truth)
    dist, t_sp = best_of(lambda: libs.scipy_distance(anchors, limit=k), REPEAT)
    assert np.array_equal(dist >= 0, truth)
    for library, seconds in [
        ("igraph", t_ig_super),
        ("igraph per-anchor", t_ig_anchor),
        ("networkit", t_nk),
        ("scipy", t_sp),
    ]:
        record("reach k=3", library, seconds)

    # --- distance: hops to the nearest anchor, unlimited
    expected = g.distance_to(anchors).fillna(-1).to_numpy(dtype=np.int64)
    _, t = best_of(lambda: g.distance_to(anchors), REPEAT)
    record("distance", "spiderpandas", t)
    dist, t, _ = best_of_query(lambda: libs.networkit_distance(anchors), 1)
    assert np.array_equal(dist, expected)
    record("distance", "networkit", t)
    dist, t = best_of(lambda: libs.scipy_distance(anchors), REPEAT)
    assert np.array_equal(dist, expected)
    record("distance", "scipy", t)

    # --- count: distinct anchors within 2 hops (only igraph has a route)
    truth_count, t = best_of(lambda: g.count_within(anchors, 2).to_numpy(), REPEAT)
    record("count k=2", "spiderpandas", t)
    counts, t = best_of(lambda: libs.igraph_count(anchors, 2), REPEAT)
    assert np.array_equal(counts, truth_count)
    record("count k=2", "igraph", t)

    # --- subset: reach k=3 for 1,000 given nodes
    w = "subset 1,000 k=3"
    truth_subset, t = best_of(
        lambda: g.has_within(anchors, k, candidates=candidate_mask).to_numpy(), REPEAT
    )
    record(w, "spiderpandas", t)
    assert np.array_equal(truth[candidates], truth_subset)  # slicing whole-graph reach agrees
    hits, t = best_of(lambda: libs.igraph_subset(anchors, candidates, k), 1)
    assert np.array_equal(hits, truth_subset)
    record(w, "igraph per-candidate", t)
    hits, t = best_of(lambda: scipy_per_candidate(forward, anchors, candidates, k), 1)
    assert np.array_equal(hits, truth_subset)
    record(w, "scipy per-candidate", t)
    for library, seconds in [
        ("igraph then slice", t_ig_super),
        ("igraph per-anchor then slice", t_ig_anchor),
        ("networkit then slice", t_nk),
        ("scipy then slice", t_sp),
    ]:
        record(w, library, seconds)
    return rows


def cell_speedups(rows: list[dict]) -> str:
    """One cell's speedup per workload against its fastest competitor, for the progress log."""
    parts = []
    for workload, group in pd.DataFrame(rows).groupby("workload", sort=False):
        spd_ms = group.loc[group["library"] == "spiderpandas", "ms"].iloc[0]
        best = group[group["library"] != "spiderpandas"].nsmallest(1, "ms").iloc[0]
        parts.append(
            f"{workload} {best['ms'] / spd_ms:.1f}x "
            f"({spd_ms:.1f} ms vs {best['library']} {best['ms']:.1f} ms)"
        )
    return "; ".join(parts)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["shape", "placement", "prevalence", "seed", "workload"]
    spd_ms = table[table["library"] == "spiderpandas"].set_index(keys)["ms"]
    others = table[table["library"] != "spiderpandas"]
    best = others.loc[others.groupby(keys)["ms"].idxmin()].set_index(keys)
    per_seed = pd.DataFrame(
        {"spd_ms": spd_ms, "best_ms": best["ms"], "best_library": best["library"]}
    )
    per_seed["speedup"] = per_seed["best_ms"] / per_seed["spd_ms"]
    grouped = per_seed.groupby(["shape", "placement", "prevalence", "workload"], sort=False)
    out = pd.DataFrame(
        {
            "spd_ms": grouped["spd_ms"].median(),
            "best_ms": grouped["best_ms"].median(),
            "best_competitor": grouped["best_library"].agg(lambda s: s.mode().iloc[0]),
            "speedup": grouped["speedup"].median(),
            "min": grouped["speedup"].min(),
            "max": grouped["speedup"].max(),
        }
    )
    out["speedup_range"] = [f"{r.speedup:.1f}x [{r.min:.1f}-{r.max:.1f}]" for r in out.itertuples()]
    return out[["spd_ms", "best_ms", "best_competitor", "speedup_range"]]


def test_speed_against_best_competitor(capsys):
    if "numba" not in spd.available_engines():
        pytest.skip("the compiled engine is needed for a fair comparison: uv sync --extra fast")

    rows: list[dict] = []
    for shape in SHAPES:
        g = spd.Graph.from_pandas(make_edges(shape))
        n = g.n_nodes  # isolated nodes are dropped
        coo = g.out_csr.tocoo()
        src, dst = coo.row.astype(np.int64), coo.col.astype(np.int64)
        libs = Libraries(src, dst, n, networkx_max_edges=0)
        forward = libs.sp.T.tocsr()
        # Compile numba kernels outside the timed region.
        g.has_within(np.zeros(n, dtype=bool), 1, engine="numba")
        g.count_within(np.zeros(n, dtype=bool), 1, engine="numba")
        for placement in PLACEMENTS:
            for p in PREVALENCES:
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    anchors = choose_anchors(g, placement, max(1, int(p * n)), rng)
                    candidates = np.sort(rng.choice(n, N_CANDIDATES, replace=False))
                    cell = {
                        "shape": shape,
                        "placement": placement,
                        "prevalence": f"{p:.1%}",
                        "seed": seed,
                    }
                    cell_rows = measure(g, libs, forward, anchors, candidates, cell)
                    rows += cell_rows
                    with capsys.disabled():
                        print(
                            f"{shape} {placement} {p:.1%} seed {seed}: {cell_speedups(cell_rows)}",
                            flush=True,
                        )

    summary = summarize(pd.DataFrame(rows))
    with capsys.disabled():
        print(f"\n\n{N:,} nodes, ~{M:,} edges per graph; seeds {SEEDS}")
        print("speedup = fastest competitor route / spiderpandas, median [min-max] over seeds")
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(summary.round(2).to_string())
        print()
