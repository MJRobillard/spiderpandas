"""Latency of the budgeted search from the anchors, on queries planned per candidate.

When the planner chooses to search from the candidates (``h = 0``), the default
``has_within`` first searches from the anchors within that plan's estimated
cost (``QueryPlan.anchor_search``). This times, for every configuration whose
plan is ``h = 0``:

``direct``   the planned per-candidate search alone
``static``   the budgeted search from the anchors, then the split it leaves
``probe``    candidates-first probing (``bench_candidates_first.py``, 5% share)

All three call the same kernels with the same setup, so only the algorithm
differs; going through ``has_within`` adds conversions of boolean masks that
evict the graph from cache and distort comparisons at this scale. Times are
the median and 95th percentile of ``--runs`` warm runs, and every answer must
equal the others'.

Usage::

    uv sync --extra fast
    uv run python benchmarks/bench_anchor_search_latency.py \\
        --edge-list data/higgs/soc-twitter-higgs.edges
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from bench_candidates_first import candidate_sets, candidates_first
from bench_real_graphs import edge_list_graph

import spiderpandas as spd
from bench_direction import choose_anchors
from bench_load import power_law_edges
from spiderpandas._engines import get_engine
from spiderpandas._planner import plan_query

KERNELS = get_engine("numba")


def plan_for(g, anchor_pos, positions, k):
    live, inputs = g._reach_inputs(anchor_pos, positions, "out")
    plan = plan_query(query="has_within", max_hops=k, direction="out", engine="numba", **inputs)
    return live, plan


def direct(g, anchor_pos, positions, k):
    live, _ = plan_for(g, anchor_pos, positions, k)
    backward, forward = g._adjacencies("out")
    with g._workspace() as workspace:
        labels = KERNELS.multi_source_bfs(
            backward.indptr, backward.indices, anchor_pos, 0, workspace
        ).distance
        found = KERNELS.per_candidate_bfs(
            forward.indptr, forward.indices, labels, positions[live], k, k, True, workspace
        )
    return found.distance >= 0


def static(g, anchor_pos, positions, k):
    live, plan = plan_for(g, anchor_pos, positions, k)
    _, forward = g._adjacencies("out")
    with g._workspace() as workspace:
        labels, plan = g._anchors_first(plan, anchor_pos, workspace)
        option = plan.final
        if option.forward_hops == 0:
            return labels[positions[live]] >= 0
        found = KERNELS.per_candidate_bfs(
            forward.indptr,
            forward.indices,
            labels,
            positions[live],
            k,
            option.forward_hops,
            True,
            workspace,
        )
    return found.distance >= 0


def probe(g, anchor_pos, positions, k):
    rng = np.random.default_rng(0)
    return candidates_first(g, KERNELS, anchor_pos, positions, k, 0.05, rng).within


VARIANTS = {"direct": direct, "static": static, "probe": probe}


def latency(fn, args, runs):
    fn(*args)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return np.median(times) * 1e3, np.percentile(times, 95) * 1e3


def run(name, g, rng, runs):
    rows = []
    n = g.n_nodes
    for scheme in ("uniform", "hubs", "clustered"):
        for p in (0.001, 0.01):
            anchors = choose_anchors(g, scheme, max(1, int(p * n)), rng)
            anchor_pos = np.flatnonzero(anchors).astype(np.int64)
            for cand_name, positions in candidate_sets(g, KERNELS, anchor_pos, 1000, rng).items():
                for k in (2, 3, 4):
                    live, plan = plan_for(g, anchor_pos, positions, k)
                    if plan.chosen.backward_hops != 0 or not np.all(live):
                        continue
                    truth = direct(g, anchor_pos, positions, k)
                    row = {"graph": name, "anchors": scheme, "p": p, "k": k}
                    row["candidates"] = cand_name
                    query = (g, anchor_pos, positions, k)
                    for variant, fn in VARIANTS.items():
                        assert np.array_equal(fn(*query), truth), variant
                        row[f"{variant}_p50"], row[f"{variant}_p95"] = latency(fn, query, runs)
                    rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edge-list", nargs="*", default=[], help="real graphs to add")
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--csv", help="write the results table to this path")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    rng = np.random.default_rng(args.seed)
    edges = power_law_edges(args.nodes, args.edges, 2.5, rng)
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(args.nodes)}))
    rows = run("synthetic", g, rng, args.runs)
    for path in args.edge_list:
        rows += run(Path(path).name.split(".")[0], edge_list_graph(Path(path)), rng, args.runs)

    table = pd.DataFrame(rows)
    for graph, part in table.groupby("graph", sort=False):
        print(f"{graph}: {len(part)} configurations planned per candidate (h = 0)")
        for variant in VARIANTS:
            ratio = part[f"{variant}_p50"] / part["direct_p50"]
            print(
                f"  {variant:7s} median p50 {part[f'{variant}_p50'].median():5.2f} ms, "
                f"p95 {part[f'{variant}_p95'].median():5.2f} ms; vs direct: geomean "
                f"{np.exp(np.log(ratio).mean()):.2f}x, best {ratio.min():.2f}x, "
                f"worst {ratio.max():.2f}x"
            )
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
