"""Search-direction benchmark: answer "is an anchor within k hops?" for every node.

Compares spiderpandas (one search outward from the anchors) with

- per-candidate search, the plan a Gremlin traversal follows: one search per
  node over out-edges, stopping at the first anchor found. It is timed on a
  random sample of candidates and extrapolated to the whole graph;
- SciPy's compiled multi-source shortest paths
  (``scipy.sparse.csgraph.dijkstra`` with ``min_only=True``);
- optionally NetworkX per-candidate search (``--networkx``; use a smaller graph).

Usage::

    uv run python benchmarks/bench_direction.py [--nodes 1000000] [--edges 10000000]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csgraph

import spiderpandas as spd
from bench_load import power_law_edges
from spiderpandas._search import neighbors


def timed(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def per_candidate(g: spd.Graph, v: int, k: int, is_anchor: np.ndarray) -> tuple[bool, int]:
    """One candidate's search over out-edges, stopping at the first anchor."""
    if is_anchor[v]:
        return True, 0
    indptr, indices = g.out_csr.indptr, g.out_csr.indices
    seen = np.array([v])
    frontier, work = seen, 0
    for _ in range(k):
        reached = neighbors(indptr, indices, frontier)
        work += len(reached)
        frontier = np.setdiff1d(np.unique(reached), seen, assume_unique=True)
        if is_anchor[frontier].any():
            return True, work
        if not len(frontier):
            break
        seen = np.union1d(seen, frontier)
    return False, work


def all_per_candidate(
    g: spd.Graph, sample: np.ndarray, k: int, is_anchor: np.ndarray
) -> list[tuple[bool, int]]:
    return [per_candidate(g, int(v), k, is_anchor) for v in sample]


def all_networkx(nx_graph: Any, sample: np.ndarray, k: int, anchors: set[int]) -> list[bool]:
    import networkx as nx

    return [
        not anchors.isdisjoint(nx.single_source_shortest_path_length(nx_graph, int(v), cutoff=k))
        for v in sample
    ]


def choose_anchors(g: spd.Graph, scheme: str, size: int, rng: np.random.Generator) -> np.ndarray:
    n = g.n_nodes
    if scheme == "uniform":
        picked = rng.choice(n, size, replace=False)
    else:  # "hubs": probability proportional to degree
        weight = (g.degree("in").to_numpy() + g.degree("out").to_numpy() + 1).astype(float)
        picked = rng.choice(n, size, replace=False, p=weight / weight.sum())
    mask = np.zeros(n, dtype=bool)
    mask[picked] = True
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--prevalence", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--hops", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--anchors", nargs="+", default=["uniform", "hubs"])
    parser.add_argument("--sample", type=int, default=300, help="candidates timed per row")
    parser.add_argument("--networkx", action="store_true", help="also time NetworkX")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    edges = power_law_edges(args.nodes, args.edges, 2.5, rng)
    nodes = pd.DataFrame({"id": np.arange(args.nodes)})
    g = spd.Graph.from_pandas(edges, nodes)
    n, m = g.n_nodes, g.stats.n_adjacent_pairs
    print(f"{g}; branching factor {g.stats.branching_factor:.1f}\n")

    nx_graph = None
    if args.networkx:
        import networkx as nx

        nx_graph = nx.DiGraph()
        nx_graph.add_nodes_from(range(n))
        nx_graph.add_edges_from(zip(edges["src"], edges["dst"], strict=True))

    rows = []
    for scheme in args.anchors:
        for p in args.prevalence:
            anchors = choose_anchors(g, scheme, max(1, int(p * n)), rng)
            sample = rng.choice(n, min(args.sample, n), replace=False)
            for k in args.hops:
                within, t_spd = timed(g.has_within, anchors, k)
                bfs = g._search(anchors, max_hops=k, direction="out")

                sources = np.flatnonzero(anchors)
                dist, t_scipy = timed(
                    csgraph.dijkstra,
                    g.in_csr,
                    unweighted=True,
                    indices=sources,
                    min_only=True,
                    limit=k,
                )
                assert np.array_equal(np.isfinite(dist), within.to_numpy())

                outcomes, t_sample = timed(all_per_candidate, g, sample, k, anchors)
                assert [hit for hit, _ in outcomes] == within.to_numpy()[sample].tolist()
                w_fwd = np.mean([w for _, w in outcomes]) * n
                t_fwd = t_sample / len(sample) * n

                row = {
                    "anchors": scheme,
                    "prevalence": p,
                    "edge_share": g.volume(anchors, "in") / m,
                    "k": k,
                    "spiderpandas_s": t_spd,
                    "scipy_s": t_scipy,
                    "per_candidate_s": t_fwd,
                    "speedup_vs_per_candidate": t_fwd / t_spd,
                    "work_ratio": w_fwd / max(bfs.edges_scanned, 1),
                    "predicted": m / max(g.volume(anchors, "in"), 1),
                }
                if nx_graph is not None:
                    target = set(np.flatnonzero(anchors).tolist())
                    _, t_nx = timed(all_networkx, nx_graph, sample, k, target)
                    row["networkx_s"] = t_nx / len(sample) * n
                rows.append(row)

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
