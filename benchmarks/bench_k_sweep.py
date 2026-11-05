"""How query time grows with the hop limit k, on SNAP's LiveJournal friendships.

The question is "which of these 1,000 users reach an anchor within k hops?" for
k = 1..8 (``--ks``), on three anchor sets: 0.1% of users uniformly, 0.1% in one
cluster, and only 10 users, where most candidates have no anchor nearby and
stopping at the first anchor helps least.

spiderpandas runs ``has_within`` and a prepared anchor set. The competitors are
each library's routes that finish on a graph this size: scipy's depth-limited
Dijkstra and networkit's reverse BFS from the anchors, and igraph's per-candidate
and per-anchor neighborhoods. A route whose run exceeds ``--cutoff`` seconds is
not run at larger k, since its cost only grows with k. Every answer must equal
spiderpandas'. All libraries run single-threaded; graph builds are not timed.
Each route is timed over warm runs until ``--runs`` runs, or ``--budget``
seconds after ``--min-runs`` runs; the CSV records the median, quartiles,
extremes and number of runs, since a millisecond of noise moves the ratio
against a millisecond query a long way.
Rows are appended to ``--csv`` as they are measured. ``--libraries`` picks the
competitors (default igraph and scipy; ``none`` times spiderpandas alone, which
skips building the other libraries' graphs). igraph's routes run in chunks and
give up once a run passes ``--cutoff``; such a route is recorded at the cutoff
with ``timed_out`` set, and not run at larger k.

Usage::

    uv run python benchmarks/bench_k_sweep.py data/livejournal/soc-LiveJournal1.txt.gz \\
        --csv benchmarks/results/k_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bench_real_graphs import edge_list_graph
from scipy.sparse.csgraph import dijkstra

import spiderpandas as spd
from bench_direction import choose_anchors


class CutOff(Exception):
    """A route passed ``--cutoff`` seconds and was abandoned."""


@dataclass(frozen=True)
class Timing:
    """Seconds per run of one route: the median and the spread around it."""

    median: float
    p25: float
    p75: float
    low: float
    high: float
    runs: int

    @classmethod
    def of(cls, times: list[float]) -> Timing:
        q = np.percentile(times, [25, 50, 75])
        return cls(float(q[1]), float(q[0]), float(q[2]), min(times), max(times), len(times))


def sample(fn: Callable[[], Any], args: argparse.Namespace) -> tuple[Any, Timing]:
    """Time warm runs of `fn` until ``--runs`` runs, or ``--budget`` seconds after
    ``--min-runs`` runs, or ``--cutoff`` seconds in all.

    A route that passes the cutoff during its first run raises :class:`CutOff`.
    """
    fn()  # warm-up, untimed
    out, times = None, []
    while len(times) < args.runs:
        start = time.perf_counter()
        try:
            out = fn()
        except CutOff:
            if not times:
                raise
            break
        times.append(time.perf_counter() - start)
        total = sum(times)
        if total >= args.cutoff or (len(times) >= args.min_runs and total >= args.budget):
            break
    return out, Timing.of(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", type=Path, help="soc-LiveJournal1.txt.gz")
    parser.add_argument("--ks", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--runs", type=int, default=30, help="most timed runs per route")
    parser.add_argument("--min-runs", type=int, default=3, help="fewest timed runs per route")
    parser.add_argument(
        "--budget", type=float, default=20.0, help="seconds per route after --min-runs"
    )
    parser.add_argument("--cutoff", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--libraries",
        nargs="+",
        choices=["igraph", "networkit", "scipy", "none"],
        default=["igraph", "scipy"],
        help="competitors to time (default: igraph scipy)",
    )
    args = parser.parse_args()
    use = set(args.libraries) - {"none"}

    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}))
    warm.has_within([True, False, False], 2)
    warm.prepare_anchors(warm.ids[:1]).has_within(2)

    g = edge_list_graph(args.edges)
    n = g.n_nodes
    rng = np.random.default_rng(args.seed)  # the draws of bench_real_graphs.livejournal, first
    cand = np.zeros(n, dtype=bool)
    cand[rng.choice(n, 1_000, replace=False)] = True
    pos = np.flatnonzero(cand)
    cand_ids = g.ids[pos]
    anchor_sets = {"uniform 0.1%": choose_anchors(g, "uniform", int(0.001 * n), rng)}
    rng.random()  # keep later draws independent of the sets above
    anchor_sets["clustered 0.1%"] = choose_anchors(g, "clustered", int(0.001 * n), rng)
    anchor_sets["10 users"] = choose_anchors(g, "uniform", 10, rng)

    G = N = None
    if use & {"igraph", "networkit"}:
        src, dst = g.out_csr.nonzero()
        if "igraph" in use:
            import igraph as ig

            G = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=True)
        if "networkit" in use:
            import networkit as nk

            nk.setNumberOfThreads(1)
            N = nk.Graph(n, directed=True)
            N.addEdges((src, dst))
        del src, dst
    print(f"{n:,} nodes, {g.n_edges:,} edges; graphs built", flush=True)

    def networkit_reverse_bfs(anchors: np.ndarray, k: int) -> np.ndarray:
        # One search from a super-source with an edge from every anchor; attaching
        # and detaching it is counted in the time.
        z = N.addNode()
        aid = np.flatnonzero(anchors)
        N.addEdges((aid, np.full(len(aid), z)))
        try:
            bfs = nk.distance.ReverseBFS(N, z, storePaths=False)
            bfs.run()
            d = np.asarray(bfs.getDistances()[:n])
        finally:
            N.removeNode(z)
        return (d[pos] >= 1) & (d[pos] <= k + 1)

    # Deep igraph searches run in chunks, which bounds their memory and lets them
    # give up once they pass the cutoff instead of finishing a run of many minutes.
    # Every neighborhood() call has a fixed cost on a graph this size (splitting
    # 1,000 candidates into 20 calls tripled the time at k = 2), so shallow
    # searches, which fit in memory and finish quickly, make a single call.
    def check(start: float) -> None:
        if time.perf_counter() - start > args.cutoff:
            raise CutOff

    def igraph_per_candidate(anchors: np.ndarray, k: int) -> np.ndarray:
        start = time.perf_counter()
        found = []
        chunk = len(pos) if k <= 3 else 50
        for i in range(0, len(pos), chunk):
            balls = G.neighborhood(pos[i : i + chunk].tolist(), order=k, mode="out")
            found += [bool(anchors[b].any()) for b in balls]
            check(start)
        return np.array(found)

    def igraph_per_anchor(anchors: np.ndarray, k: int) -> np.ndarray:
        start = time.perf_counter()
        within = np.zeros(n, dtype=bool)
        aid = np.flatnonzero(anchors).tolist()
        chunk = len(aid) if k <= 2 else 64
        for i in range(0, len(aid), chunk):
            for ball in G.neighborhood(aid[i : i + chunk], order=k, mode="in"):
                within[ball] = True
            check(start)
        return within[pos]

    def scipy_depth_limited(anchors: np.ndarray, k: int) -> np.ndarray:
        # in_csr's row a lists the nodes with an edge into a: one hop backward.
        d = dijkstra(
            g.in_csr, indices=np.flatnonzero(anchors), unweighted=True, limit=k, min_only=True
        )
        return np.isfinite(d)[pos]

    competitors = {
        "scipy depth-limited Dijkstra": scipy_depth_limited,
        "networkit reverse BFS": networkit_reverse_bfs,
        "igraph per-candidate": igraph_per_candidate,
        "igraph per-anchor union": igraph_per_anchor,
    }
    competitors = {r: fn for r, fn in competitors.items() if r.split()[0] in use}
    fields = ["anchors", "n_anchors", "k", "exposed", "route", "seconds"]
    fields += ["p25_s", "p75_s", "min_s", "max_s", "runs", "timed_out", "plan"]
    with open(args.csv, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for label, anchors in anchor_sets.items():
            prepared = g.prepare_anchors(g.ids[anchors])
            stopped: set[str] = set()
            for k in args.ks:
                plain, t_plain = sample(
                    lambda a=anchors, k=k: g.has_within(a, k, candidates=cand), args
                )
                truth = plain.to_numpy()
                fast, t_fast = sample(
                    lambda p=prepared, k=k: p.has_within(k, candidates=cand_ids), args
                )
                assert np.array_equal(fast.to_numpy(), truth)
                plan = plain.attrs["plan"].final
                base = {"anchors": label, "n_anchors": int(anchors.sum()), "k": k}
                base["exposed"] = int(truth.sum())
                rows: list[tuple[str, Timing | None, str]] = [
                    ("spiderpandas has_within", t_plain, f"{plan.strategy} h={plan.backward_hops}"),
                    ("spiderpandas prepared", t_fast, ""),
                ]
                for route, fn in competitors.items():
                    if route in stopped:
                        continue
                    try:
                        answer, timing = sample(lambda fn=fn, a=anchors, k=k: fn(a, k), args)
                    except CutOff:
                        rows.append((route, None, ""))
                        stopped.add(route)
                        print(f"{label}, k={k}: {route} passed {args.cutoff:g} s", flush=True)
                        continue
                    assert np.array_equal(answer, truth), route
                    rows.append((route, timing, ""))
                for route, timing, plan_text in rows:
                    if timing is None:
                        # Recorded at the cutoff, a lower bound on the route's time.
                        measured = {"seconds": args.cutoff, "runs": 0, "timed_out": True}
                    else:
                        measured = {
                            "seconds": timing.median,
                            "p25_s": timing.p25,
                            "p75_s": timing.p75,
                            "min_s": timing.low,
                            "max_s": timing.high,
                            "runs": timing.runs,
                            "timed_out": False,
                        }
                    out.writerow(base | {"route": route, "plan": plan_text} | measured)
                f.flush()
                line = (
                    f"{label}, k={k}: exposed {base['exposed']}; has_within median "
                    f"{t_plain.median * 1e3:.1f} ms (IQR {t_plain.p25 * 1e3:.1f}-"
                    f"{t_plain.p75 * 1e3:.1f}, {t_plain.runs} runs; {rows[0][2]}), prepared "
                    f"{t_fast.median * 1e3:.1f} ms"
                )
                finished = [(r, t) for r, t, _ in rows if not r.startswith("spider") and t]
                if finished:
                    route, t = min(finished, key=lambda rt: rt[1].median)
                    line += (
                        f"; fastest other {route} {t.median * 1e3:.0f} ms ({t.runs} runs) -> "
                        f"{t.median / t_plain.median:.0f}x "
                        f"({t.p25 / t_plain.p75:.0f}-{t.p75 / t_plain.p25:.0f}x)"
                    )
                print(line, flush=True)


if __name__ == "__main__":
    main()
