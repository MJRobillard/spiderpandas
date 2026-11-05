"""Candidates-first probing: search a sample of candidates before committing to a plan.

The planner estimates the cost of searching from each candidate from the
anchors' global edge share. Its sequential test (``planner.adaptive``) can only
correct one way: it searches from the anchors first, then replans toward a
deeper search from the anchors when candidate searches hit too rarely. When
anchors are denser near the candidates than the global share predicts, the
search from the anchors is already paid for, and the cheaper per-candidate
plan is never found.

Candidates-first reverses the order. It runs full-depth per-candidate searches
on random candidates, in doubling batches, until they have read
``--probe-share`` of the chosen plan's estimated cost. Those answers are
final; nothing from the anchors has been spent. The measured entries per
search price per-candidate search for the rest, the observed hit rate
rescales the planner's estimates of the other splits, and the cheaper of the
two answers the remaining candidates.

For every configuration, times:

``static``           ``has_within`` as it runs by default
``adaptive``         ``has_within`` with ``planner.adaptive`` (the sequential test)
``probe <share>``    candidates-first, for each ``--probe-share``
``oracle``           the fastest fixed split, found by running every split

Candidate sets are ``random`` (uniform nodes), ``near`` (nodes within two hops
of an anchor, so every search hits at once), and ``mixed`` (half of each).
Every variant's answers must equal the others'.

Usage::

    uv sync --extra fast
    uv run python benchmarks/bench_candidates_first.py [--csv results.csv]
    uv run python benchmarks/bench_candidates_first.py --elliptic elliptic_bitcoin_dataset \\
        --anchors illicit
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd

import spiderpandas as spd
from bench_direction import choose_anchors
from bench_load import power_law_edges
from bench_planner import elliptic_graph, run_split
from spiderpandas._engines import get_engine
from spiderpandas._planner import plan_query

FIRST_BATCH = 32


@dataclasses.dataclass
class ProbeResult:
    within: np.ndarray
    probed: int
    final_h: int
    probe_entries: int
    planned_h: int


def candidates_first(g, kernels, anchor_pos, positions, k, probe_share, rng) -> ProbeResult:
    """has_within for `positions`, probing per-candidate search before choosing a split."""
    live, inputs = g._reach_inputs(anchor_pos, positions, "out")
    searched = positions[live]
    within = np.zeros(len(positions), dtype=bool)
    plan = plan_query(query="has_within", max_hops=k, direction="out", engine="numba", **inputs)
    planned_h = plan.chosen.backward_hops
    if not len(searched):
        return ProbeResult(within, 0, planned_h, 0, planned_h)
    backward, forward = g._adjacencies("out")
    fwd_degree = g._search_degrees("out")[1]
    distance = np.full(len(searched), -1, dtype=np.int64)
    with g._workspace() as workspace:
        # Depth 0: only the anchors are labeled, at a cost proportional to their number.
        labels = kernels.multi_source_bfs(
            backward.indptr, backward.indices, anchor_pos, 0, workspace
        ).distance
        order = rng.permutation(len(searched))
        budget = probe_share * plan.chosen.estimated_entries
        probed = entries = hits = 0
        size = FIRST_BATCH
        while probed < len(order) and (planned_h == 0 or entries < budget):
            batch = np.sort(order[probed : probed + size])
            found = kernels.per_candidate_bfs(
                forward.indptr, forward.indices, labels, searched[batch], k, k, True, workspace
            )
            distance[batch] = found.distance
            entries += found.edges_scanned
            hits += int(np.count_nonzero(found.distance >= 0))
            probed += len(batch)
            size *= 2
        rest = np.sort(order[probed:])
        final_h = 0
        if len(rest):
            per_candidate = next(o for o in plan.options if o.backward_hops == 0)
            expected = per_candidate.hit_rate or 0.0
            scale = 1.0
            if expected:
                # One planned search's worth of prior keeps the rate positive.
                scale = (hits + 1) / (entries + 1 / expected) / expected
            replanned = plan_query(
                query="has_within",
                max_hops=k,
                direction="out",
                engine="numba",
                hit_rate_scale=scale,
                **inputs
                | {
                    "n_candidates": len(rest),
                    "candidate_volume": int(fwd_degree[searched[rest]].sum()),
                },
            )
            measured = entries / probed * len(rest)
            deeper = min(
                (o for o in replanned.options if o.backward_hops > 0),
                key=lambda o: o.estimated_entries,
            )
            final_h = 0 if measured <= deeper.estimated_entries else deeper.backward_hops
            if final_h == k:
                labels = kernels.multi_source_bfs(
                    backward.indptr, backward.indices, anchor_pos, k, workspace
                ).distance
                distance[rest] = labels[searched[rest]]
            else:
                if final_h:
                    labels = kernels.multi_source_bfs(
                        backward.indptr, backward.indices, anchor_pos, final_h, workspace
                    ).distance
                distance[rest] = kernels.per_candidate_bfs(
                    forward.indptr,
                    forward.indices,
                    labels,
                    searched[rest],
                    k,
                    k - final_h,
                    True,
                    workspace,
                ).distance
    within[live] = distance >= 0
    return ProbeResult(within, probed, final_h, entries, planned_h)


def best_of(fn, repeat):
    fn()  # untimed warm-up
    best, out = float("inf"), None
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return out, best


def candidate_sets(g, kernels, anchor_pos, size, rng) -> dict[str, np.ndarray]:
    n = g.n_nodes
    backward, _ = g._adjacencies("out")
    near_pool = np.flatnonzero(
        kernels.multi_source_bfs(backward.indptr, backward.indices, anchor_pos, 2).distance > 0
    )
    sets = {"random": rng.choice(n, min(size, n), replace=False)}
    if len(near_pool):
        sets["near"] = rng.choice(near_pool, min(size, len(near_pool)), replace=False)
        half = min(size // 2, len(near_pool))
        sets["mixed"] = np.union1d(
            rng.choice(near_pool, half, replace=False), rng.choice(n, size - half, replace=False)
        )
    return {name: np.sort(c).astype(np.int64) for name, c in sets.items()}


def measure(g, kernels, anchors, anchor_pos, positions, k, args) -> dict:
    """Time every variant on one configuration; all must give the same answers."""
    mask = np.zeros(g.n_nodes, dtype=bool)
    mask[positions] = True
    plan = g.explain(anchors, k, candidates=mask, engine="numba")
    splits = {}
    truth = None
    for option in plan.options:
        h = option.backward_hops
        if option != plan.chosen and option.estimated_entries > args.budget:
            continue
        within, splits[h] = run_split(g, kernels, anchor_pos, positions, k, h, args.repeat)
        assert truth is None or np.array_equal(within, truth)
        truth = within

    def query():
        return g.has_within(anchors, k, candidates=mask, engine="numba")

    times = {"oracle": min(splits.values())}
    result, times["static"] = best_of(query, args.repeat)
    assert np.array_equal(result.to_numpy(), truth), "static"
    with spd.option_context("planner.adaptive", True):
        result, times["adaptive"] = best_of(query, args.repeat)
    assert np.array_equal(result.to_numpy(), truth), "adaptive"
    adaptive_h = result.attrs["plan"].final.backward_hops
    probes = {}
    for share in args.probe_share:

        def probe(share=share):
            rng = np.random.default_rng(0)
            return candidates_first(g, kernels, anchor_pos, positions, k, share, rng)

        probes[share], times[f"probe {share:g}"] = best_of(probe, args.repeat)
        assert np.array_equal(probes[share].within, truth), f"probe {share:g}"
    return {
        "n_candidates": len(positions),
        "k": k,
        "exposed": int(truth.sum()),
        "planned_h": plan.chosen.backward_hops,
        "fastest_h": min(splits, key=splits.get),
        "adaptive_h": adaptive_h,
        **{f"probe {s:g} h": pr.final_h for s, pr in probes.items()},
        **{f"probe {s:g} probed": pr.probed for s, pr in probes.items()},
        **{f"{v}_s": t for v, t in times.items()},
        **{f"{v}_regret": t / times["oracle"] for v, t in times.items()},
        **{f"t_h{h}": t for h, t in splits.items()},
        "variants": list(times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--exponent", type=float, default=2.5, help="degree power-law exponent")
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--hops", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--candidates", type=int, nargs="+", default=[1_000, 100_000])
    parser.add_argument(
        "--anchors",
        nargs="+",
        default=["uniform", "hubs", "clustered"],
        choices=["uniform", "hubs", "clustered", "illicit"],
    )
    parser.add_argument("--elliptic", metavar="DIR", help="run on the Elliptic graph in DIR")
    parser.add_argument("--probe-share", type=float, nargs="+", default=[0.05, 0.2])
    parser.add_argument("--budget", type=float, default=3e9, help="max estimated entries per split")
    parser.add_argument("--repeat", type=int, default=3)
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
            anchor_pos = np.flatnonzero(anchors).astype(np.int64)
            for size in args.candidates:
                for cand_name, positions in candidate_sets(
                    g, kernels, anchor_pos, size, rng
                ).items():
                    mask = np.zeros(n, dtype=bool)
                    mask[positions] = True
                    for k in args.hops:
                        row = measure(g, kernels, anchors, anchor_pos, positions, k, args)
                        rows.append(row | {"anchors": scheme, "prevalence": p})
                        print(
                            f"{scheme:9s} p={p:<6.3g} {cand_name:6s} T={len(positions):>7,} "
                            f"k={k} exposed {row['exposed'] / len(positions):4.0%}  "
                            f"planned h={row['planned_h']} fastest h={row['fastest_h']}  regret "
                            + " ".join(
                                f"{v} {row[f'{v}_regret']:.2f}"
                                for v in row["variants"]
                                if v != "oracle"
                            )
                            + f"  (oracle {row['oracle_s'] * 1e3:.1f} ms)",
                            flush=True,
                        )
                        rows[-1]["candidates"] = cand_name

    variants = rows[0]["variants"] if rows else []
    table = pd.DataFrame(rows).drop(columns="variants", errors="ignore")
    print(f"\n{len(table)} configurations; regret = time / fastest fixed split")
    for v in variants:
        if v == "oracle":
            continue
        regret = table[f"{v}_regret"]
        geomean = float(np.exp(np.log(regret).mean()))
        print(
            f"{v:>12}: geomean {geomean:.2f}, median {regret.median():.2f}, "
            f"worst {regret.max():.2f}, total {table[f'{v}_s'].sum():.2f} s"
        )
    for name, part in table.groupby("candidates"):
        print(
            f"  {name:6s}: "
            + ", ".join(
                f"{v} {float(np.exp(np.log(part[f'{v}_regret']).mean())):.2f}"
                for v in variants
                if v != "oracle"
            )
        )
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
