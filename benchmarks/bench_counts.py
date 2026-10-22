"""Counting benchmark: distinct anchors within k hops, per anchor or per candidate.

Counting cannot stop early, so the two strategies are one search per anchor
(cost grows with the number of anchors) and one search per candidate (cost
grows with the number of candidates). Times both, compiled and
single-threaded, checks they agree, and reports the planner's choice. Also
times walk counting, which is k sparse matrix-vector products.

Usage::

    uv sync --extra fast
    uv run python benchmarks/bench_counts.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import spiderpandas as spd
from bench_direction import choose_anchors
from bench_load import power_law_edges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.0001, 0.001, 0.01])
    parser.add_argument("--hops", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--candidates", type=int, nargs="+", default=[1_000, 0], help="0 = all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    rng = np.random.default_rng(args.seed)
    edges = power_law_edges(args.nodes, args.edges, 2.5, rng)
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(args.nodes)}))
    n = g.n_nodes
    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0], "dst": [1]}))
    for strategy in ("anchors", "candidates"):
        warm.count_within([True, False], 1, strategy=strategy, engine="numba")
    print(f"{g}; branching factor {g.stats.branching_factor:.1f}\n")

    rows = []
    for p in args.prevalence:
        anchors = choose_anchors(g, "uniform", max(1, int(p * n)), rng)
        for size in args.candidates:
            mask = np.zeros(n, dtype=bool)
            if size:
                mask[rng.choice(n, size, replace=False)] = True
            else:
                mask[:] = True
            for k in args.hops:
                times, answers = {}, []
                for strategy in ("anchors", "candidates"):
                    start = time.perf_counter()
                    result = g.count_within(
                        anchors, k, candidates=mask, strategy=strategy, engine="numba"
                    )
                    times[strategy] = time.perf_counter() - start
                    answers.append(result.to_numpy())
                assert np.array_equal(answers[0], answers[1])
                chosen = g.explain(anchors, k, query="count_within", candidates=mask).strategy
                fastest = min(times, key=times.get)
                rows.append(
                    {
                        "prevalence": p,
                        "anchors": int(anchors.sum()),
                        "candidates": int(mask.sum()),
                        "k": k,
                        "from_anchors_s": times["anchors"],
                        "from_candidates_s": times["candidates"],
                        "chosen": chosen,
                        "fastest": fastest,
                        "regret": times[chosen] / times[fastest],
                    }
                )
                print(
                    f"p={p:<7} T={int(mask.sum()):>9,} k={k}  anchors {times['anchors']:7.3f}s"
                    f"  candidates {times['candidates']:7.3f}s  chose {chosen}",
                    flush=True,
                )

    anchors = choose_anchors(g, "uniform", max(1, int(0.01 * n)), rng)
    for k in args.hops:
        start = time.perf_counter()
        g.count_walks(anchors, k)
        print(f"count_walks k={k}: {time.perf_counter() - start:.3f}s for every node")

    table = pd.DataFrame(rows)
    print(f"\nfaster strategy chosen in {(table['chosen'] == table['fastest']).mean():.0%} of rows")
    with pd.option_context("display.width", 200):
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
