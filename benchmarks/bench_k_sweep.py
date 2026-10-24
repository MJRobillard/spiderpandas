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
Rows are appended to ``--csv`` as they are measured.

Usage::

    uv run python benchmarks/bench_k_sweep.py data/livejournal/soc-LiveJournal1.txt.gz \\
        --csv benchmarks/results/k_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bench_real_graphs import edge_list_graph
from scipy.sparse.csgraph import dijkstra

import spiderpandas as spd
from bench_direction import choose_anchors


def best(fn: Callable[[], Any], repeat: int) -> tuple[Any, float]:
    out, times = None, []
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return out, min(times)


def main() -> None:
    import igraph as ig
    import networkit as nk

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", type=Path, help="soc-LiveJournal1.txt.gz")
    parser.add_argument("--ks", type=int, nargs="+", default=list(range(1, 9)))
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--cutoff", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    nk.setNumberOfThreads(1)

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

    src, dst = g.out_csr.nonzero()
    G = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=True)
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

    def igraph_per_candidate(anchors: np.ndarray, k: int) -> np.ndarray:
        balls = G.neighborhood(pos.tolist(), order=k, mode="out")
        return np.array([bool(anchors[b].any()) for b in balls])

    def igraph_per_anchor(anchors: np.ndarray, k: int) -> np.ndarray:
        within = np.zeros(n, dtype=bool)
        for ball in G.neighborhood(np.flatnonzero(anchors).tolist(), order=k, mode="in"):
            within[ball] = True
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
    fields = ["anchors", "n_anchors", "k", "exposed", "route", "seconds", "plan"]
    with open(args.csv, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for label, anchors in anchor_sets.items():
            prepared = g.prepare_anchors(g.ids[anchors])
            stopped: set[str] = set()
            for k in args.ks:
                plain, t_plain = best(lambda a=anchors, k=k: g.has_within(a, k, candidates=cand), 3)
                truth = plain.to_numpy()
                fast, t_fast = best(lambda p=prepared, k=k: p.has_within(k, candidates=cand_ids), 3)
                assert np.array_equal(fast.to_numpy(), truth)
                plan = plain.attrs["plan"].final
                base = {"anchors": label, "n_anchors": int(anchors.sum()), "k": k}
                base["exposed"] = int(truth.sum())
                rows = [
                    ("spiderpandas has_within", t_plain, f"{plan.strategy} h={plan.backward_hops}"),
                    ("spiderpandas prepared", t_fast, ""),
                ]
                for route, fn in competitors.items():
                    if route in stopped:
                        continue
                    answer, t = best(lambda fn=fn, a=anchors, k=k: fn(a, k), args.repeat)
                    assert np.array_equal(answer, truth), route
                    rows.append((route, t, ""))
                    if t > args.cutoff:
                        stopped.add(route)
                for route, seconds, plan_text in rows:
                    out.writerow(base | {"route": route, "seconds": seconds, "plan": plan_text})
                f.flush()
                fastest = min(
                    (r for r in rows if not r[0].startswith("spider")), key=lambda r: r[1]
                )
                print(
                    f"{label}, k={k}: exposed {base['exposed']}; has_within {t_plain * 1e3:.1f} ms "
                    f"({rows[0][2]}), prepared {t_fast * 1e3:.1f} ms; fastest other {fastest[0]} "
                    f"{fastest[1] * 1e3:.0f} ms -> {fastest[1] / min(t_plain, t_fast):.0f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
