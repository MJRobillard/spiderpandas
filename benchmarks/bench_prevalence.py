"""How query time scales with anchor prevalence, on SNAP's LiveJournal friendships.

"Which of these 1,000 users reach an anchor within k hops?" with uniformly drawn
anchors at 0.1%, 1%, 5%, 10% and 20% of users, for k = 2, 3 and 4. spiderpandas
runs ``has_within`` and a prepared anchor set (preparation timed separately);
scipy runs its best route, one depth-limited Dijkstra from all anchors, read at
the candidates. Every spiderpandas answer must equal scipy's. Times are the best
of ``--repeat`` runs; single-threaded; the graph build is not timed.

Usage::

    uv run python benchmarks/bench_prevalence.py data/livejournal/soc-LiveJournal1.txt.gz \\
        --csv benchmarks/results/prevalence.csv
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bench_real_graphs import edge_list_graph
from scipy.sparse.csgraph import dijkstra

import spiderpandas as spd

PREVALENCES = (0.001, 0.01, 0.05, 0.10, 0.20)
KS = (2, 3, 4)


def best(fn: Callable[[], Any], repeat: int) -> tuple[Any, float]:
    out = fn()  # warm-up, not kept
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return out, min(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("edges", type=Path, help="soc-LiveJournal1.txt.gz")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()

    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}))
    warm.has_within([True, False, False], 2)
    warm.prepare_anchors(warm.ids[:1]).has_within(2)

    g = edge_list_graph(args.edges)
    n = g.n_nodes
    rng = np.random.default_rng(args.seed)
    cand = np.zeros(n, dtype=bool)
    cand[rng.choice(n, 1_000, replace=False)] = True
    pos = np.flatnonzero(cand)
    cand_ids = g.ids[pos]
    print(f"{n:,} nodes, {g.n_edges:,} edges", flush=True)

    rows = []
    for p in PREVALENCES:
        anchors = np.zeros(n, dtype=bool)
        anchors[rng.choice(n, int(p * n), replace=False)] = True
        aid = np.flatnonzero(anchors)
        start = time.perf_counter()
        prepared = g.prepare_anchors(g.ids[aid])
        prepare_s = time.perf_counter() - start
        for k in KS:
            plain, t_plain = best(
                lambda a=anchors, k=k: g.has_within(a, k, candidates=cand), args.repeat
            )
            fast, t_fast = best(
                lambda p=prepared, k=k: p.has_within(k, candidates=cand_ids), args.repeat
            )
            # in_csr's row a lists the users with an edge into a: one hop backward.
            truth, t_scipy = best(
                lambda aid=aid, k=k: np.isfinite(
                    dijkstra(g.in_csr, indices=aid, unweighted=True, limit=k, min_only=True)
                )[pos],
                args.repeat,
            )
            assert np.array_equal(plain.to_numpy(), truth), "has_within"
            assert np.array_equal(fast.to_numpy(), truth), "prepared"
            plan = plain.attrs["plan"].final
            base = {"prevalence": p, "n_anchors": len(aid), "k": k, "exposed": int(truth.sum())}
            for route, seconds in (
                ("spiderpandas has_within", t_plain),
                ("spiderpandas prepared", t_fast),
                ("scipy depth-limited Dijkstra", t_scipy),
            ):
                rows.append(base | {"route": route, "ms": seconds * 1e3})
            rows.append(base | {"route": "spiderpandas prepare_anchors", "ms": prepare_s * 1e3})
            print(
                f"{p:.1%} ({len(aid):,}), k={k}: reached {base['exposed']}; has_within "
                f"{t_plain * 1e3:.2f} ms ({plan.strategy} h={plan.backward_hops}), prepared "
                f"{t_fast * 1e3:.2f} ms (prepare {prepare_s * 1e3:.0f} ms once), scipy "
                f"{t_scipy * 1e3:.0f} ms -> {t_scipy / min(t_plain, t_fast):.0f}x",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
