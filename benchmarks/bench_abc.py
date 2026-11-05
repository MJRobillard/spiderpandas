"""ABC against igraph and spiderpandas on AIGER circuits, such as EPFL's MtM set.

ABC (https://github.com/berkeley-abc/abc) has no "within k hops of an anchor"
command, so ``abc/khop_abc.c`` answers it in C on ABC's AIG package: a fan-in
search from each candidate that stops at the first anchor, and a multi-source
search from the anchors along ABC's static fanouts. The anchors, candidates and
k match ``bench_real_graphs.py --iscas`` for the same seed, and every answer
must equal spiderpandas'.

Each library gets its best setup, timed step by step and kept out of the query
times, which are the best of ``--repeat`` warm runs:

- spiderpandas reads the AIGER file, builds the graph, computes the components
  and planner statistics, then prepares each anchor set once
  (:meth:`Graph.prepare_anchors`) and answers from it. Plain ``has_within``
  with node ids, which prepares nothing, is timed for reference.
- ABC reads the file with its own reader and builds static fanouts (used by
  the fanout route only), then sets each anchor set's flags once.
- igraph builds its graph from the edge arrays (it has no AIGER reader; the
  extraction is not timed), then builds each anchor set's boolean mask once.

Build ABC's library, then the probe::

    git clone https://github.com/berkeley-abc/abc && make -C abc -j16 libabc.a ABC_USE_NO_READLINE=1
    gcc -O3 -march=native $(abc/arch_flags) -Iabc/src benchmarks/abc/khop_abc.c abc/libabc.a \\
        -lm -ldl -lpthread -lstdc++ -o benchmarks/abc/khop_abc

Usage::

    uv run python benchmarks/bench_abc.py --abc benchmarks/abc/khop_abc \\
        data/epfl/EPFLfull/MtM/*/aiger/*.aig --csv benchmarks/results/abc.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bench_real_graphs import aiger_decoder, aiger_netlist, best

import spiderpandas as spd


def anchor_and_candidate_sets(n: int, observed: np.ndarray, seed: int):
    """Anchor and candidate positions as ``bench_real_graphs.iscas`` draws them, in order."""
    rng = np.random.default_rng(seed)
    anchors = {
        f"uniform {share:.1%}": np.sort(rng.choice(n, max(1, int(share * n)), replace=False))
        for share in (0.001, 0.01)
    }
    candidates = {
        "outputs": np.flatnonzero(observed),
        "random": np.sort(rng.choice(n, min(1_000, n), replace=False)),
    }
    return anchors, candidates


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def run(path: Path, args, rows: list[dict[str, Any]]) -> None:
    import igraph as ig

    setup: list[tuple[str, str, float]] = []  # (library, step, seconds)
    load: dict[str, float] = {}
    g, observed = aiger_netlist(path, load)
    setup += [
        ("spiderpandas", "read AIGER header and outputs", load["read"]),
        ("spiderpandas", "decode fan-ins", load["decode"]),
        ("spiderpandas", "build graph (both adjacencies)", load["build"]),
    ]
    _, s = timed(lambda: g._components)
    setup.append(("spiderpandas", "weakly connected components", s))
    _, s = timed(lambda: (g._component_entries("out"), g._branching_factor("out")))
    setup.append(("spiderpandas", "planner statistics (degrees, branching factor)", s))

    edges = np.column_stack(g.out_csr.nonzero())
    start = time.perf_counter()
    G = ig.Graph(n=g.n_nodes, edges=edges, directed=True)
    setup.append(("igraph", "build graph", time.perf_counter() - start))
    del edges

    anchor_sets, candidate_sets = anchor_and_candidate_sets(g.n_nodes, observed, args.seed)
    work = Path(tempfile.mkdtemp(prefix=f"abc-{path.stem}-"))
    cases = []
    for a_label, a_pos in anchor_sets.items():
        a_ids = g.ids[a_pos]
        prepared, s = timed(lambda a_ids=a_ids: g.prepare_anchors(a_ids))
        setup.append(("spiderpandas", f"prepare anchors, {a_label}", s))

        def make_mask(a_pos=a_pos):
            mask = np.zeros(g.n_nodes, dtype=bool)
            mask[a_pos] = True
            return mask

        mask, s = timed(make_mask)
        setup.append(("igraph", f"anchor mask, {a_label}", s))
        first = True
        for c_label, c_pos in candidate_sets.items():
            c_ids = g.ids[c_pos]
            for k in (2, 4, 8):
                if first:  # allocates the prepared set's per-candidate scratch
                    _, s = timed(lambda p=prepared, k=k, c=c_ids: p.has_within(k, candidates=c))
                    setup.append(("spiderpandas", f"first query, {a_label}", s))
                    first = False
                result, t_prep, _ = best(
                    lambda p=prepared, k=k, c=c_ids: p.has_within(k, candidates=c), args.repeat
                )
                truth = result.to_numpy()
                plain, t_plain, _ = best(
                    lambda k=k, a_ids=a_ids, c_ids=c_ids: g.has_within(a_ids, k, candidates=c_ids),
                    args.repeat,
                )
                assert np.array_equal(plain.to_numpy(), truth), "has_within"

                def igraph_cone(mask=mask, c_pos=c_pos, k=k, G=G):
                    balls = G.neighborhood(c_pos.tolist(), order=k, mode="out")
                    return np.array([bool(mask[ball].any()) for ball in balls])

                out, t_ig, _ = best(igraph_cone, args.repeat)
                assert np.array_equal(out, truth), "igraph"
                query = work / f"q{len(cases)}.bin"
                header = [k, len(a_pos), len(c_pos)]
                np.concatenate([header, a_pos, c_pos]).astype(np.int32).tofile(query)
                plan = result.attrs["plan"].chosen
                cases.append(
                    {
                        "query": query,
                        "truth": truth,
                        "base": {
                            "dataset": path.stem,
                            "workload": "query",
                            "anchors": a_label,
                            "n_anchors": len(a_pos),
                            "candidates": c_label,
                            "n_candidates": len(c_pos),
                            "k": k,
                            "exposed": int(truth.sum()),
                        },
                        "times": {
                            "spiderpandas prepared": t_prep,
                            "spiderpandas has_within": t_plain,
                            "igraph per-candidate": t_ig,
                        },
                        "plan": f"{plan.strategy} h={plan.backward_hops}",
                    }
                )

    del G
    proc = subprocess.run(
        [str(args.abc), str(path), str(args.repeat), *(str(c["query"]) for c in cases)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    setup += [
        ("ABC", "read AIGER (Gia_AigerRead)", lines[0]["read_s"]),
        ("ABC", "static fanouts (fanout route only)", lines[0]["fanout_start_s"]),
    ]
    marked = set()
    for case, line in zip(cases, lines[1:], strict=True):
        answer = np.fromfile(f"{case['query']}.out", dtype=np.uint8).astype(bool)
        assert np.array_equal(answer, case["truth"]), f"ABC {case['query']}"
        case["times"] |= {"ABC cone": line["cone_s"], "ABC fanout": line["fanout_s"]}
        a_label = case["base"]["anchors"]
        if a_label not in marked:  # the probe re-marks per query; the first one is the setup
            setup.append(("ABC", f"set anchor flags, {a_label}", line["mark_s"]))
            marked.add(a_label)

    print(f"\n{path.stem}: {g.n_nodes:,} nodes, {g.n_edges:,} edges")
    print("  setup:")
    for library in ("spiderpandas", "ABC", "igraph"):
        steps = [(step, s) for lib, step, s in setup if lib == library]
        total = sum(s for _, s in steps)
        print(f"    {library}: {total:.2f} s")
        for step, s in steps:
            print(f"      {step}: {s * 1e3:,.1f} ms")
            rows.append(
                {"dataset": path.stem, "workload": "setup", "route": library, "step": step}
                | {"seconds": s}
            )
    print(f"  queries (ms, best of {args.repeat}):")
    routes = list(cases[0]["times"])
    print("    anchors, candidates, k, exposed | " + " | ".join(routes) + " | spiderpandas plan")
    for case in cases:
        b = case["base"]
        print(
            f"    {b['anchors']} ({b['n_anchors']:,}), {b['candidates']} ({b['n_candidates']:,}), "
            f"k={b['k']}, {b['exposed']} | "
            + " | ".join(f"{case['times'][r] * 1e3:.2f}" for r in routes)
            + f" | {case['plan']}",
            flush=True,
        )
        for route, s in case["times"].items():
            rows.append(b | {"route": route, "seconds": s, "plan": case["plan"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("circuits", type=Path, nargs="+", help="binary AIGER files")
    parser.add_argument("--abc", type=Path, required=True, help="the built khop_abc probe")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", help="write all measurements to this path")
    args = parser.parse_args()
    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")

    # Compile every kernel before anything is timed.
    aiger_decoder()(np.zeros(2, dtype=np.uint8), 0, 1, 1, np.empty(2, dtype=np.int64))
    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}))
    _ = warm._components
    warm.has_within([True, False, False], 2, direction="out")
    warm.prepare_anchors(warm.ids[:1]).has_within(2, candidates=warm.ids[1:])

    rows: list[dict[str, Any]] = []
    for path in args.circuits:
        run(path, args, rows)
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
