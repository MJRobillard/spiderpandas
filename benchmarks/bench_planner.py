"""Planner benchmark: does the planner choose the fastest way to answer?

For every configuration (anchor scheme x prevalence x hop limit x number of
candidates), times every split of the reach query: ``h`` hops backward from the
anchors, then ``k - h`` hops forward from each candidate. ``h = k`` is the
search from the anchors, ``h = 0`` the per-candidate search. Reports the
planner's choice, the measured fastest split, and the regret
``time(chosen) / time(fastest)``. All splits must return identical answers.

Then times the whole query several ways: the static plan without and with the
budgeted search from the anchors (``QueryPlan.anchor_search``), replanning on the
budget trigger alone, and
replanning on the budget plus a sequential test: pooled (every entry a
trial), conditional with independent entries (every candidate a trial,
conditioned on its reach), and conditional with beta-binomial dispersion
across candidates (the default). Their regret is end-to-end
time over the fastest split plus the static plan's overhead outside the
searches. Overhead is measured on the variant without the search from the anchors,
which always runs the chosen split.

Splits whose estimated cost exceeds ``--budget`` adjacency entries are not run
and are reported as skipped; the planner's own choice is always run.

On ``--elliptic DIR``, ``--anchors illicit`` uses the dataset's own labels,
which cluster in time steps and short payment chains rather than being placed
by a generator.

Usage::

    uv sync --extra fast
    uv run python benchmarks/bench_planner.py --budget 1e9 [--csv results.csv]
    # held-out graph used in docs/theory.md
    uv run python benchmarks/bench_planner.py --budget 1e9 \
        --nodes 500000 --edges 10000000 --exponent 2.2 --seed 1
"""

from __future__ import annotations

import argparse
import time
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import spiderpandas as spd
from bench_direction import choose_anchors
from bench_load import power_law_edges
from spiderpandas import _sequential
from spiderpandas import graph as graph_module
from spiderpandas._engines import get_engine


@contextmanager
def replanning(**settings):
    """Turn replanning on, with `settings` patched into ``spiderpandas._sequential``."""
    with spd.option_context("planner.adaptive", True), mock.patch.multiple(_sequential, **settings):
        yield


VARIANTS = {
    "no anchor search": lambda: mock.patch.object(graph_module, "ANCHOR_SEARCH_BUDGET", 0.0),
    "static": lambda: spd.option_context("planner.adaptive", False),
    "budget": lambda: replanning(TEST=None),
    "pooled": lambda: replanning(TEST="pooled"),
    "independent": lambda: replanning(TEST="conditional", DISPERSION=float("inf")),
    "conditional": lambda: replanning(TEST="conditional"),
}


def run_split(g, kernels, anchors, positions, k, h, repeat):
    """Reach within k for the candidates with a backward search of depth h; best of `repeat`."""
    backward, forward = g._adjacencies("out")
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        labels = kernels.multi_source_bfs(backward.indptr, backward.indices, anchors, h).distance
        if h == k:
            distance = labels[positions]
        else:
            distance = kernels.per_candidate_bfs(
                forward.indptr, forward.indices, labels, positions, k, k - h, True
            ).distance
        best = min(best, time.perf_counter() - start)
    return distance >= 0, best


def elliptic_graph(data_dir: Path) -> spd.Graph:
    """The Elliptic payment graph, with an ``illicit`` column from its labels."""
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    nodes = pd.DataFrame({"id": classes["txId"], "illicit": classes["class"].astype(str) == "1"})
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    edges.columns = ["src", "dst"]
    return spd.Graph.from_pandas(edges, nodes)


def run_query(g, anchors, mask, k, repeat, variant):
    """End-to-end has_within under one replanning variant; best of `repeat`."""
    best = float("inf")
    with VARIANTS[variant]():
        g.has_within(anchors, k, candidates=mask, engine="numba")  # untimed warm-up
        for _ in range(repeat):
            start = time.perf_counter()
            result = g.has_within(anchors, k, candidates=mask, engine="numba")
            best = min(best, time.perf_counter() - start)
    return result, best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--exponent", type=float, default=2.5, help="degree power-law exponent")
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--hops", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--candidates", type=int, nargs="+", default=[1_000, 0], help="0 = all")
    parser.add_argument(
        "--anchors",
        nargs="+",
        default=["uniform", "hubs"],
        choices=["uniform", "hubs", "clustered", "illicit"],
        help="'illicit' (with --elliptic) uses the dataset's own labels at their own prevalence",
    )
    parser.add_argument(
        "--elliptic",
        metavar="DIR",
        help="run on the Elliptic graph in DIR instead of a synthetic one",
    )
    parser.add_argument("--budget", type=float, default=3e9, help="max estimated entries per run")
    parser.add_argument("--repeat", type=int, default=3, help="runs per split; best is kept")
    parser.add_argument("--csv", help="write the results table to this path")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    kernels = get_engine("numba")
    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0], "dst": [1]}))
    warm.has_within([True, False], 2, strategy="bidirectional", engine="numba")
    warm.has_within([True, False], 2, strategy="candidates", engine="numba")

    rng = np.random.default_rng(args.seed)
    if args.elliptic:
        g = elliptic_graph(Path(args.elliptic))
    else:
        if "illicit" in args.anchors:
            parser.error("--anchors illicit needs --elliptic")
        edges = power_law_edges(args.nodes, args.edges, args.exponent, rng)
        g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(args.nodes)}))
    n = g.n_nodes
    print(f"{g}; branching factor {g.stats.branching_factor:.1f}\n")

    rows = []
    for scheme in args.anchors:
        prevalences = [float(g.nodes["illicit"].mean())] if scheme == "illicit" else args.prevalence
        for p in prevalences:
            anchors = (
                g.nodes["illicit"].to_numpy()
                if scheme == "illicit"
                else choose_anchors(g, scheme, max(1, int(p * n)), rng)
            )
            for size in args.candidates:
                mask = np.zeros(n, dtype=bool)
                if size:
                    mask[rng.choice(n, size, replace=False)] = True
                else:
                    mask[:] = True
                positions = np.flatnonzero(mask).astype(np.int64)
                for k in args.hops:
                    plan = g.explain(anchors, k, candidates=mask, engine="numba")
                    times: dict[int, float] = {}
                    answers = []
                    for option in plan.options:
                        h = option.backward_hops
                        if option != plan.chosen and option.estimated_entries > args.budget:
                            continue
                        distance, seconds = run_split(
                            g, kernels, anchors, positions, k, h, args.repeat
                        )
                        times[h] = seconds
                        answers.append(distance)
                    assert all(np.array_equal(a, answers[0]) for a in answers)

                    best = min(times, key=times.get)
                    chosen = plan.chosen.backward_hops
                    query_s, final_h, n_replans = {}, None, 0
                    for variant in VARIANTS:
                        result, query_s[variant] = run_query(
                            g, anchors, mask, k, args.repeat, variant
                        )
                        assert np.array_equal(result.to_numpy(), answers[0])
                        if variant == "conditional":
                            final_h = result.attrs["plan"].final.backward_hops
                            n_replans = len(result.attrs["plan"].replans)
                    overhead = max(query_s["no anchor search"] - times[chosen], 0.0)
                    row = {
                        "anchors": scheme,
                        "prevalence": p,
                        "edge_share": plan.edge_share,
                        "mean_degree": plan.mean_degree,
                        "branching_factor": plan.branching_factor,
                        "candidates": len(positions),
                        "k": k,
                        "chosen_h": chosen,
                        "fastest_h": best,
                        "regret": times[chosen] / times[best],
                        "chosen_s": times[chosen],
                        "fastest_s": times[best],
                        "final_h": final_h,
                        "replans": n_replans,
                        **{f"{v}_s": t for v, t in query_s.items()},
                        **{f"{v}_regret": t / (times[best] + overhead) for v, t in query_s.items()},
                        "skipped_h": [
                            o.backward_hops for o in plan.options if o.backward_hops not in times
                        ],
                        **{f"t_h{h}": seconds for h, seconds in times.items()},
                    }
                    rows.append(row)
                    print(
                        f"{scheme:8s} p={p:<6} T={len(positions):>9,} k={k}  "
                        f"chosen h={chosen} fastest h={best} final h={final_h}  "
                        f"regret no-anchor-search {row['no anchor search_regret']:.2f} "
                        f"static {row['static_regret']:.2f} "
                        f"budget {row['budget_regret']:.2f} "
                        f"pooled {row['pooled_regret']:.2f} "
                        f"independent {row['independent_regret']:.2f} "
                        f"conditional {row['conditional_regret']:.2f}",
                        flush=True,
                    )

    table = pd.DataFrame(rows)
    picked = (table["chosen_h"] == table["fastest_h"]).mean()
    print(
        f"\nfastest split chosen in {picked:.0%} of {len(table)} configurations; "
        f"median regret {table['regret'].median():.2f}, worst {table['regret'].max():.2f}"
    )
    for variant in VARIANTS:
        regret = table[f"{variant}_regret"]
        geomean = float(np.exp(np.log(regret).mean()))
        print(
            f"{variant:>16}: end-to-end regret geomean {geomean:.2f}, worst {regret.max():.2f}, "
            f"total {table[f'{variant}_s'].sum():.2f} s"
        )
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
