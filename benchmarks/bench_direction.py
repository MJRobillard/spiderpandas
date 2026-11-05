"""Search-direction benchmark: is an anchor within k hops of every node?

Separates the effect of the algorithm from the effect of the implementation
with a 2x2 design, every cell single-threaded and checked for identical
answers:

    =========  ==========================  ======================
               per-candidate (early exit)  from the anchors
    =========  ==========================  ======================
    numpy      A (sampled, extrapolated)   B
    numba      C (every node)              D
    =========  ==========================  ======================

C / D is the algorithm's effect with both sides compiled. A / C and B / D are
the implementation's effect with the algorithm held fixed.

Independent compiled libraries (``--references``, needs the ``bench``
dependency group) provide reference points: igraph and networkit searching from
the anchors through a virtual super-source, and igraph's compiled per-candidate
k-hop neighborhood (sampled; it cannot stop early). Graph construction time is
reported separately from query time.

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/bench_direction.py [--references] [--csv results.csv]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import breadth_first_order

import spiderpandas as spd
from bench_load import power_law_edges
from spiderpandas._engines import get_engine


def timed(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def choose_anchors(g: spd.Graph, scheme: str, size: int, rng: np.random.Generator) -> np.ndarray:
    """`size` anchors placed by `scheme`.

    ``"uniform"`` picks nodes at random, ``"hubs"`` with probability proportional
    to degree, and ``"clustered"`` takes the `size` nodes nearest a random node,
    ignoring direction: the worst case for "the rare class is spread out".
    """
    n = g.n_nodes
    if scheme == "uniform":
        picked = rng.choice(n, size, replace=False)
    elif scheme == "hubs":
        weight = (g.degree("in").to_numpy() + g.degree("out").to_numpy() + 1).astype(float)
        picked = rng.choice(n, size, replace=False, p=weight / weight.sum())
    elif scheme == "clustered":
        picked = _ball(g, size, rng)
    else:
        raise ValueError(f"unknown anchor scheme {scheme!r}")
    mask = np.zeros(n, dtype=bool)
    mask[picked] = True
    return mask


def _ball(g: spd.Graph, size: int, rng: np.random.Generator) -> np.ndarray:
    """The `size` nodes first reached by an undirected search from a random node."""
    for _ in range(100):
        order = breadth_first_order(
            g._undirected_csr,
            int(rng.integers(g.n_nodes)),
            directed=False,
            return_predecessors=False,
        )
        if len(order) >= size:
            return order[:size]
    raise RuntimeError("no component large enough for a clustered anchor set")


class References:
    """igraph and networkit, each given its fastest route to the same answers."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, n: int) -> None:
        import igraph as ig
        import networkit as nk

        self.nk, self.n = nk, n
        start = time.perf_counter()
        self.ig_graph = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=True)
        self.ig_build_s = time.perf_counter() - start
        start = time.perf_counter()
        # Reversed edges: a search out of the super-source walks edges backward.
        self.nk_graph = nk.Graph(n, directed=True)
        self.nk_graph.addEdges((dst, src))
        self.nk_build_s = time.perf_counter() - start

    def igraph_within(self, anchors: np.ndarray, k: int) -> tuple[np.ndarray, float, float]:
        """Super-source z with edges anchor -> z; nodes reaching z in k + 1 hops."""
        start = time.perf_counter()
        h = self.ig_graph.copy()
        h.add_vertices(1)
        h.add_edges([(int(a), self.n) for a in np.flatnonzero(anchors)])
        setup = time.perf_counter() - start
        reached, query = timed(h.neighborhood, self.n, order=k + 1, mode="in")
        within = np.zeros(self.n, dtype=bool)
        within[[v for v in reached if v != self.n]] = True
        return within, query, setup

    def networkit_distance(self, anchors: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Unlimited-depth distances from a super-source z with edges z -> anchor."""
        start = time.perf_counter()
        # The copy constructor drops direction unless it is restated.
        g = self.nk.Graph(self.nk_graph, weighted=False, directed=True)
        z = g.addNode()
        sources = np.flatnonzero(anchors)
        g.addEdges((np.full(len(sources), z), sources))
        setup = time.perf_counter() - start
        bfs = self.nk.distance.BFS(g, z, storePaths=False)
        _, query = timed(bfs.run)
        distance = np.asarray(bfs.getDistances()[: self.n])
        return distance, query, setup

    def igraph_per_candidate(self, sample: np.ndarray, k: int) -> float:
        """Compiled per-candidate k-hop neighborhood; it cannot stop early."""
        _, seconds = timed(self.ig_graph.neighborhood_size, sample.tolist(), order=k, mode="out")
        return seconds / len(sample) * self.n


def compile_numba() -> float:
    """First call of each numba kernel in this process: compilation or cache load."""
    g = spd.Graph.from_pandas(pd.DataFrame({"src": [0], "dst": [1]}), compute_stats=False)
    engine = get_engine("numba")
    start = time.perf_counter()
    engine.multi_source_bfs(g.in_csr.indptr, g.in_csr.indices, np.array([True, False]), 1)
    engine.per_candidate_bfs(
        g.out_csr.indptr, g.out_csr.indices, np.array([0, -1]), np.array([1]), 1, 1, False
    )
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--hops", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--anchors", nargs="+", default=["uniform", "hubs"])
    parser.add_argument("--sample", type=int, default=300, help="candidates timed for cell A")
    parser.add_argument("--references", action="store_true", help="also time igraph/networkit")
    parser.add_argument("--csv", help="write the results table to this path")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    print(f"numba first-call time (compile or cache load): {compile_numba():.2f} s")

    rng = np.random.default_rng(args.seed)
    edges = power_law_edges(args.nodes, args.edges, 2.5, rng)
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(args.nodes)}))
    n, m = g.n_nodes, g.stats.n_adjacent_pairs
    print(f"{g}; branching factor {g.stats.branching_factor:.1f}")

    refs = None
    if args.references:
        refs = References(edges["src"].to_numpy(), edges["dst"].to_numpy(), n)
        print(f"build: igraph {refs.ig_build_s:.1f} s, networkit {refs.nk_build_s:.1f} s")
    print()

    numpy_engine, numba_engine = get_engine("numpy"), get_engine("numba")
    forward = g.out_csr
    everyone = np.arange(n, dtype=np.int64)
    rows = []
    for scheme in args.anchors:
        for p in args.prevalence:
            anchors = choose_anchors(g, scheme, max(1, int(p * n)), rng)
            labels = np.where(anchors, 0, -1).astype(np.int64)
            sample = rng.choice(n, min(args.sample, n), replace=False).astype(np.int64)
            scheme_rows = []
            for k in args.hops:
                b, t_b = timed(g.has_within, anchors, k, engine="numpy")
                d, t_d = timed(g.has_within, anchors, k, engine="numba")
                w_d = g._search(anchors, max_hops=k, direction="out", engine="numba").edges_scanned
                c, t_c = timed(
                    numba_engine.per_candidate_bfs,
                    forward.indptr,
                    forward.indices,
                    labels,
                    everyone,
                    k,
                    k,
                    False,
                )
                a, t_a = timed(
                    numpy_engine.per_candidate_bfs,
                    forward.indptr,
                    forward.indices,
                    labels,
                    sample,
                    k,
                    k,
                    False,
                )
                truth = d.to_numpy()
                assert np.array_equal(b.to_numpy(), truth)
                assert np.array_equal(c.distance >= 0, truth)
                assert np.array_equal(a.distance >= 0, truth[sample])

                t_a_all = t_a / len(sample) * n
                row = {
                    "anchors": scheme,
                    "prevalence": p,
                    "edge_share": g.volume(anchors, "in") / m,
                    "k": k,
                    "A_s": t_a_all,
                    "B_s": t_b,
                    "C_s": t_c,
                    "D_s": t_d,
                    "algorithm_time_C/D": t_c / t_d,
                    "algorithm_work_C/D": c.edges_scanned / max(w_d, 1),
                    "impl_per_candidate_A/C": t_a_all / t_c,
                    "impl_from_anchors_B/D": t_b / t_d,
                }
                if refs is not None:
                    within, t_ig, setup_ig = refs.igraph_within(anchors, k)
                    assert np.array_equal(within, truth)
                    row["igraph_s"] = t_ig
                    row["igraph_setup_s"] = setup_ig
                    row["igraph_per_candidate_s"] = refs.igraph_per_candidate(sample, k)
                scheme_rows.append(row)
                print(
                    f"{scheme:8s} p={p:<6} k={k}  C/D time {row['algorithm_time_C/D']:8.1f}x"
                    f"  work {row['algorithm_work_C/D']:8.1f}x",
                    flush=True,
                )

            if refs is not None:
                full, t_full = timed(g.distance_to, anchors, engine="numba")
                distance, t_nk, setup_nk = refs.networkit_distance(anchors)
                reached = full.notna().to_numpy()
                assert np.array_equal(distance < np.finfo(float).max / 2, reached)
                assert np.array_equal(distance[reached] - 1, full.to_numpy()[reached])
                for row in scheme_rows:
                    row["D_unlimited_s"] = t_full
                    row["networkit_unlimited_s"] = t_nk
                    row["networkit_setup_s"] = setup_nk
            rows.extend(scheme_rows)

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print()
        print(table.round(3).to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
