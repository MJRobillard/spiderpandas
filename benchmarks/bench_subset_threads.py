"""Subset queries at 1 and many threads, every route in one session on the same candidates.

The question is "which of these candidates reach an anchor within k hops?" on
SNAP's LiveJournal friendships, for candidate sets of 1,000 to 100,000 users
and uniform anchors at several prevalences. Routes:

* ``spiderpandas has_within`` and ``spiderpandas prepared`` (anchors prepared
  once per anchor set and thread count; ``prepare_ms`` records preparing plus
  a first query on a candidate set that is not timed), at each ``--threads``;
* ``graphblas bfs`` (python-graphblas over SuiteSparse:GraphBLAS): a BFS from
  every anchor at once to depth k, then the candidates' entries. It pushes
  from the frontier while it is small and pulls over the unreached rows once
  it is large, with the best of three switch points, at each ``--threads``;
* ``scipy dijkstra``: depth-limited Dijkstra from the anchors, single-threaded.

GraphBLAS and SciPy answer for every node, so their time does not depend on
the candidates; each is timed per anchor set and k and reported against
every candidate set. Every route runs on the same ``--sets`` candidate sets
(fresh sets, so a prepared query cannot reuse an earlier answer) and every
answer must equal spiderpandas'. Graph builds are not timed. The GraphBLAS
loop runs in Python: ``graphblas_floor_ms`` is the same loop on a 10-node
graph, the part of its time that is interpreter overhead rather than
SuiteSparse.

Usage::

    uv run --group bench python benchmarks/bench_subset_threads.py \\
        data/livejournal/soc-LiveJournal1.txt.gz --csv benchmarks/results/subset_threads.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import graphblas as gb
import numba
import numpy as np
import scipy.sparse as sp
from bench_real_graphs import edge_list_graph
from scipy.sparse.csgraph import dijkstra

import spiderpandas as spd
from bench_direction import choose_anchors


class GraphBLASReach:
    """Multi-source BFS to depth k with python-graphblas, push or pull per level."""

    def __init__(self, out_csr: sp.csr_array) -> None:
        pattern = out_csr.astype(bool)
        # Held by column, a product with a sparse frontier pushes from its
        # entries; held by row, a masked product pulls over the unreached rows.
        self.by_column = gb.io.from_scipy_sparse(pattern.tocsc())
        self.by_row = gb.io.from_scipy_sparse(pattern)
        self.n = out_csr.shape[0]

    def reached(self, anchors: np.ndarray, k: int, pull_share: float) -> np.ndarray:
        """Whether each node reaches an anchor within k hops along out-edges."""
        index = np.flatnonzero(anchors)
        seen = gb.Vector.from_coo(index, True, size=self.n)
        frontier = gb.Vector.from_coo(index, True, size=self.n)
        for _ in range(k):
            if frontier.nvals == 0:
                break
            matrix = self.by_row if frontier.nvals > pull_share * self.n else self.by_column
            frontier(~seen.S, replace=True) << matrix.mxv(frontier, gb.semiring.any_pair)
            seen(frontier.S) << True
        out = np.zeros(self.n, dtype=bool)
        out[seen.to_coo()[0]] = True
        return out


def median_ms(fn: Callable[[], Any], runs: int) -> tuple[Any, float]:
    """Result of `fn` and the median of `runs` warm timings, in milliseconds."""
    result = fn()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, float(np.median(times)) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--sets", type=int, default=5, help="candidate sets per size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()

    g = edge_list_graph(args.edges)
    n = g.n_nodes
    rng = np.random.default_rng(args.seed)
    anchor_sets = {p: choose_anchors(g, "uniform", int(p * n), rng) for p in args.prevalence}
    # One untimed set per size for warm-ups, then the timed sets.
    candidate_sets = {
        size: [g.ids[np.sort(rng.choice(n, size, replace=False))] for _ in range(args.sets + 1)]
        for size in args.sizes
    }
    grb = GraphBLASReach(g.out_csr)
    tiny = GraphBLASReach(sp.csr_array(sp.eye(10, format="csr", dtype=bool)))
    _, floor = median_ms(lambda: tiny.reached(np.eye(1, 10, dtype=bool)[0], max(args.ks), 1.0), 21)
    print(f"{g}\nGraphBLAS loop on a 10-node graph: {floor:.3f} ms", flush=True)

    fields = ["anchors", "k", "candidates", "threads", "route", "ms", "min_ms", "max_ms"]
    fields += ["prepare_ms", "plan", "graphblas_floor_ms"]
    with open(args.csv, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()

        def write(**row: Any) -> None:
            out.writerow({"graphblas_floor_ms": round(floor, 3), **row})
            f.flush()
            print(
                f"p={row['anchors']:<6} k={row['k']} T={row['candidates']:>7,} "
                f"thr={row['threads']:>2} {row['route']:<26} {row['ms']:9.2f} ms",
                flush=True,
            )

        for p, anchors in anchor_sets.items():
            for k in args.ks:
                numba.set_num_threads(1)
                _, scipy_ms = median_ms(
                    lambda a=anchors, k=k: dijkstra(
                        g.in_csr,
                        indices=np.flatnonzero(a),
                        unweighted=True,
                        limit=k,
                        min_only=True,
                    ),
                    3,
                )
                scipy_reach = np.isfinite(
                    dijkstra(
                        g.in_csr,
                        indices=np.flatnonzero(anchors),
                        unweighted=True,
                        limit=k,
                        min_only=True,
                    )
                )
                for threads in args.threads:
                    numba.set_num_threads(threads)
                    gb.ss.config["nthreads"] = threads
                    trial = {}
                    for s in (1 / 8, 1 / 20, 2.0):  # 2.0: never pull
                        trial[s] = median_ms(lambda a=anchors, k=k, s=s: grb.reached(a, k, s), 3)[1]
                    share = min(trial, key=trial.__getitem__)
                    grb_reach, grb_ms = median_ms(
                        lambda a=anchors, k=k, s=share: grb.reached(a, k, s), 5
                    )
                    assert np.array_equal(grb_reach, scipy_reach), (p, k, threads)
                    with spd.option_context("compute.threads", threads):
                        start = time.perf_counter()
                        prepared = g.prepare_anchors(anchors)
                        prepared.has_within(k, candidates=candidate_sets[args.sizes[0]][0])
                        prepare_ms = (time.perf_counter() - start) * 1e3
                        for size, sets in candidate_sets.items():
                            # Warm the labels to depth k on the untimed set.
                            prepared.has_within(k, candidates=sets[0])
                            g.has_within(anchors, k, candidates=sets[0])
                            timed: dict[str, list[float]] = {"has_within": [], "prepared": []}
                            plan = ""
                            for ids in sets[1:]:
                                positions = g.to_internal(ids)
                                for route, fn in (
                                    (
                                        "has_within",
                                        lambda a=anchors, k=k, c=ids: g.has_within(
                                            a, k, candidates=c
                                        ),
                                    ),
                                    (
                                        "prepared",
                                        lambda pr=prepared, k=k, c=ids: pr.has_within(
                                            k, candidates=c
                                        ),
                                    ),
                                ):
                                    start = time.perf_counter()
                                    result = fn()
                                    timed[route].append((time.perf_counter() - start) * 1e3)
                                    assert np.array_equal(
                                        result.to_numpy(), scipy_reach[positions]
                                    ), (p, k, size, threads, route)
                                    if route == "has_within":
                                        final = result.attrs["plan"].final
                                        plan = f"{final.strategy} h={final.backward_hops}"
                            for route, times in timed.items():
                                write(
                                    anchors=p,
                                    k=k,
                                    candidates=size,
                                    threads=threads,
                                    route=f"spiderpandas {route}",
                                    ms=float(np.median(times)),
                                    min_ms=min(times),
                                    max_ms=max(times),
                                    prepare_ms=round(prepare_ms, 1) if route == "prepared" else "",
                                    plan=plan if route == "has_within" else "",
                                )
                            write(
                                anchors=p,
                                k=k,
                                candidates=size,
                                threads=threads,
                                route="graphblas bfs",
                                ms=grb_ms,
                                min_ms="",
                                max_ms="",
                                prepare_ms="",
                                plan="",
                            )
                            if threads == args.threads[0]:
                                write(
                                    anchors=p,
                                    k=k,
                                    candidates=size,
                                    threads=1,
                                    route="scipy dijkstra",
                                    ms=scipy_ms,
                                    min_ms="",
                                    max_ms="",
                                    prepare_ms="",
                                    plan="",
                                )
    print("done; every route's answers equal")


if __name__ == "__main__":
    main()
