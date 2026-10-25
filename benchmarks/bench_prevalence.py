"""How query time and memory scale with anchor prevalence, on SNAP's LiveJournal friendships.

"Which of these 1,000 users reach an anchor within k out-hops?" with uniformly
drawn anchors at 0.1% to 50% of users, for k = 2, 3 and 4. One *query* is one
call that answers for all 1,000 candidates; every time below is for one query,
never a sum over queries.

Routes:

- ``spiderpandas has_within``: ``g.has_within(anchors, k, candidates=...)``.
  Stateless, so every call pays for the whole search.
- ``spiderpandas prepare + first query``: ``g.prepare_anchors(anchors)`` and
  its first ``has_within(k)``. The search from the anchors runs inside that
  first query and is cached on the prepared object, so this is the one-off
  setup cost of a prepared anchor set.
- ``spiderpandas prepared query``: a later ``has_within(k)`` on the same
  prepared object, each on a fresh draw of 1,000 candidates, so it is the
  marginal cost of one more query once the anchors are prepared.
- ``scipy depth-limited Dijkstra``: one unweighted Dijkstra from all anchors
  with ``limit=k, min_only=True`` on SciPy's own reversed CSR, read at the
  candidates. Stateless, like ``has_within``.

Times are the best of ``--repeat`` warm runs (the setup route builds a fresh
prepared object for each run); single-threaded. Every answer must equal
SciPy's. ``peak_mb`` is the peak resident memory above what was resident
before the call, read from ``VmHWM`` after resetting it through
``/proc/self/clear_refs`` (Linux only), in a separate untimed run.
``retained_mb`` is what a prepared object keeps resident after its first query.

One-off rows (no prevalence) time the pipeline before any query: reading the
edge list, building the spiderpandas graph, its first-use indexes (weak
components, degrees, statistics; paid on the first query of any kind), and
building SciPy's CSR from the same edges. A full pipeline for one query is
then build (+ indexing) + query, which the plot reports.

Usage::

    uv run python benchmarks/bench_prevalence.py data/livejournal/soc-LiveJournal1.txt.gz \\
        --csv benchmarks/results/prevalence_livejournal.csv
"""

from __future__ import annotations

import argparse
import gc
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

import spiderpandas as spd

PREVALENCES = (0.001, 0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
KS = (2, 3, 4)
N_CANDIDATES = 1_000


def best(fn: Callable[[], Any], repeat: int) -> tuple[Any, float]:
    out = fn()  # warm-up, not kept
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return out, min(times)


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def _status_kb(field: str) -> int:
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith(field):
                return int(line.split()[1])
    raise KeyError(field)


def rss_mb() -> float:
    return _status_kb("VmRSS:") / 1024


def peak_mb(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run `fn` once; return its result and peak resident memory above the starting level."""
    gc.collect()
    before = rss_mb()
    with open("/proc/self/clear_refs", "w") as clear:
        clear.write("5")  # resets VmHWM to the current resident size
    out = fn()
    return out, max(_status_kb("VmHWM:") / 1024 - before, 0.0)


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

    rows: list[dict[str, Any]] = []

    def one_off(route: str, seconds: float, mb: float) -> None:
        rows.append({"route": route, "ms": seconds * 1e3, "peak_mb": mb})
        print(f"{route}: {seconds:.2f} s, peak +{mb:,.0f} MB", flush=True)

    # The same edges and graph as bench_real_graphs.edge_list_graph, with each step timed.
    edges, t_read = timed(
        lambda: pd.read_csv(
            args.edges, sep=r"\s+", header=None, names=["src", "dst"], dtype=np.int64, comment="#"
        )
    )
    edges = edges[edges.src != edges.dst]
    n = int(edges.values.max()) + 1
    one_off("edge list read", t_read, 0.0)

    def build_graph(edges: pd.DataFrame = edges) -> spd.Graph:
        return spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(n)}))

    def build_scipy(edges: pd.DataFrame = edges) -> sp.csr_array:
        # Row a lists the users with an edge into a: one hop backward.
        ones = np.ones(len(edges), dtype=np.float64)
        return sp.csr_array((ones, (edges.dst.to_numpy(), edges.src.to_numpy())), shape=(n, n))

    (g, t_build), mb = peak_mb(partial(timed, build_graph))
    one_off("spiderpandas graph build", t_build, mb)
    assert g.n_nodes == n and np.array_equal(g.ids, np.arange(n))
    (in_csr, t_scipy_build), mb = peak_mb(partial(timed, build_scipy))
    one_off("scipy CSR build", t_scipy_build, mb)
    del edges, build_graph, build_scipy
    gc.collect()

    # First-use indexes: whichever query runs first on a graph pays for them.
    one = np.zeros(n, dtype=bool)
    one[0] = True
    (_, t_index), mb = peak_mb(
        lambda: timed(
            lambda: (
                g.has_within(one, 2, candidates=one),
                g.prepare_anchors(g.ids[:1]).has_within(2, candidates=g.ids[:1]),
            )
        )
    )
    one_off("spiderpandas first-use indexing", t_index, mb)
    print(f"{n:,} nodes, {g.n_edges:,} edges; resident {rss_mb():,.0f} MB", flush=True)

    rng = np.random.default_rng(args.seed)  # candidates, then anchors: the original draws
    cand = np.zeros(n, dtype=bool)
    cand[rng.choice(n, N_CANDIDATES, replace=False)] = True
    pos = np.flatnonzero(cand)
    cand_ids = g.ids[pos]
    fresh_rng = np.random.default_rng(args.seed + 1)  # fresh candidates for prepared queries

    for p in PREVALENCES:
        anchors = np.zeros(n, dtype=bool)
        anchors[rng.choice(n, int(p * n), replace=False)] = True
        aid = np.flatnonzero(anchors)
        anchor_ids = g.ids[aid]
        for k in KS:
            base = {"prevalence": p, "n_anchors": len(aid), "k": k}

            def scipy_reach(aid=aid, k=k) -> np.ndarray:
                return np.isfinite(
                    dijkstra(in_csr, indices=aid, unweighted=True, limit=k, min_only=True)
                )

            full, t_scipy = best(scipy_reach, args.repeat)
            _, m_scipy = peak_mb(scipy_reach)
            truth = full[pos]

            plain, t_plain = best(
                lambda a=anchors, k=k: g.has_within(a, k, candidates=cand), args.repeat
            )
            _, m_plain = peak_mb(lambda a=anchors, k=k: g.has_within(a, k, candidates=cand))
            assert np.array_equal(plain.to_numpy(), truth), "has_within"

            def setup(a=anchor_ids, k=k) -> tuple[Any, pd.Series]:
                prepared = g.prepare_anchors(a)
                return prepared, prepared.has_within(k, candidates=cand_ids)

            setups = []
            for _ in range(args.repeat):
                gc.collect()
                setups.append(timed(setup)[1])
                gc.collect()  # drop this run's prepared object before the next
            t_setup = min(setups)
            before = rss_mb()
            (prepared, first), m_setup = peak_mb(setup)
            retained = rss_mb() - before
            assert np.array_equal(first.to_numpy(), truth), "prepared, first query"

            query_times = []
            for _ in range(args.repeat):
                fresh = np.sort(fresh_rng.choice(n, N_CANDIDATES, replace=False))
                answer, seconds = timed(
                    lambda f=fresh, pr=prepared, k=k: pr.has_within(k, candidates=g.ids[f])
                )
                assert np.array_equal(answer.to_numpy(), full[fresh]), "prepared, later query"
                query_times.append(seconds)
            t_query = min(query_times)
            fresh = np.sort(fresh_rng.choice(n, N_CANDIDATES, replace=False))
            _, m_query = peak_mb(
                lambda f=fresh, pr=prepared, k=k: pr.has_within(k, candidates=g.ids[f])
            )
            del prepared, first
            gc.collect()

            base["exposed"] = int(truth.sum())
            for route, seconds, mb in (
                ("spiderpandas has_within", t_plain, m_plain),
                ("spiderpandas prepare + first query", t_setup, m_setup),
                ("spiderpandas prepared query", t_query, m_query),
                ("scipy depth-limited Dijkstra", t_scipy, m_scipy),
            ):
                rows.append(base | {"route": route, "ms": seconds * 1e3, "peak_mb": mb})
            rows[-3]["retained_mb"] = retained
            plan = plain.attrs["plan"].final
            print(
                f"{p:.1%} ({len(aid):,}), k={k}: reached {base['exposed']}; has_within "
                f"{t_plain * 1e3:.1f} ms ({plan.strategy} h={plan.backward_hops}, "
                f"+{m_plain:.0f} MB); prepare+first {t_setup * 1e3:.0f} ms "
                f"(+{m_setup:.0f} MB, keeps {retained:.0f} MB), then {t_query * 1e3:.2f} ms/query; "
                f"scipy {t_scipy * 1e3:.0f} ms (+{m_scipy:.0f} MB)",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
