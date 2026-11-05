"""Subset betweenness: NetworkX with and without source-target pruning.

``nx.betweenness_centrality_subset(G, S, T)`` runs one search per source over
everything that source reaches. Only nodes in fwd(S) ∩ bwd(T), reachable from
a source and able to reach a target, can lie on a source-target path, so the
same call on the subgraph induced by those nodes returns identical values, and
every other node scores 0. Four routes to the same answer:

``networkx``          the call on the whole graph
``networkx lazy``     the same algorithm on the whole graph, but each search
                      creates its bookkeeping only for nodes it reaches;
                      NetworkX fills ``sigma`` and ``P`` for all n nodes per
                      source, which dominates when sources reach little
``networkx + prune``  pruning computed with NetworkX itself (two multi-source
                      BFS); what a change inside NetworkX could do
``networkx + spd``    pruning computed with ``Graph.path_nodes``

Pruned routes are timed end to end: pruning, copying the induced subgraph and
the call. Building the spiderpandas graph is a one-off cost reported
separately. Every pruned result is checked against the whole-graph one.

Sources are drawn uniformly from nodes with an out-edge. Targets are drawn in
two ways: ``any``, uniformly from nodes with an in-edge, and ``reachable``,
uniformly from nodes some source reaches, so that source-target paths exist
even in graphs made of many small pieces. Graphs:

- a synthetic power-law graph, whose giant strongly connected component leaves
  little to prune;
- Elliptic (``--elliptic DIR``), 49 time steps of short-lived payment flows;
- any whitespace-separated edge list (``--edge-list PATH``).

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/bench_subset_betweenness.py \
        [--elliptic PATH/elliptic_bitcoin_dataset] [--edge-list PATH ...]
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.centrality.betweenness import _rescale
from networkx.algorithms.centrality.betweenness_subset import _accumulate_subset

import spiderpandas as spd
from bench_load import power_law_edges


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def load_edge_list(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path, sep=r"\s+", comment="#", header=None, names=["src", "dst"], dtype=np.int64
    )


def load_elliptic(data_dir: str) -> pd.DataFrame:
    edges = pd.read_csv(Path(data_dir) / "elliptic_txs_edgelist.csv")
    edges.columns = ["src", "dst"]
    return edges


def relabel(edges: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """Number nodes 0..n-1 so spiderpandas positions and NetworkX nodes coincide."""
    codes, uniques = pd.factorize(pd.concat([edges["src"], edges["dst"]], ignore_index=True))
    m = len(edges)
    return codes[:m].astype(np.int64), codes[m:].astype(np.int64), len(uniques)


def prune_networkx(G: nx.DiGraph, sources: list[int], targets: list[int]) -> set[int]:
    forward = {v for layer in nx.bfs_layers(G, sources) for v in layer}
    backward = {v for layer in nx.bfs_layers(G.reverse(copy=False), targets) for v in layer}
    return forward & backward


def betweenness_lazy(G: nx.DiGraph, sources: list[int], targets: list[int]) -> dict[int, float]:
    """``nx.betweenness_centrality_subset``, unweighted and unnormalized, with lazy search state.

    Identical to NetworkX except that ``P`` and ``sigma`` start empty instead
    of holding an entry for every node, so a search costs what it reaches.
    """
    betweenness = dict.fromkeys(G, 0.0)
    for s in sources:
        stack: list[int] = []
        preds: defaultdict[int, list[int]] = defaultdict(list)
        sigma: defaultdict[int, float] = defaultdict(float)
        sigma[s] = 1.0
        dist = {s: 0}
        queue = deque([s])
        while queue:
            v = queue.popleft()
            stack.append(v)
            dv, sigmav = dist[v], sigma[v]
            for w in G[v]:
                if w not in dist:
                    queue.append(w)
                    dist[w] = dv + 1
                if dist[w] == dv + 1:
                    sigma[w] += sigmav
                    preds[w].append(v)
        betweenness = _accumulate_subset(betweenness, stack, preds, sigma, s, targets)
    return _rescale(
        betweenness, len(G), normalized=False, directed=G.is_directed(), endpoints=False
    )


def betweenness_on(
    G: nx.DiGraph, keep: set[int], sources: list[int], targets: list[int]
) -> tuple[dict[int, float], int, float, float]:
    """Subset betweenness on the subgraph induced by `keep`, zero elsewhere.

    Also returns the subgraph's edge count and the copy and call times.
    """
    H, copy_s = timed(lambda: G.subgraph(keep).copy())
    pruned, call_s = timed(
        lambda: nx.betweenness_centrality_subset(
            H, [s for s in sources if s in keep], [t for t in targets if t in keep]
        )
    )
    scores = dict.fromkeys(G, 0.0)
    scores.update(pruned)
    return scores, H.number_of_edges(), copy_s, call_s


def agree(expected: dict[int, float], observed: dict[int, float]) -> bool:
    nodes = list(expected)
    return bool(np.allclose([expected[v] for v in nodes], [observed[v] for v in nodes], rtol=1e-9))


def run_graph(name: str, edges: pd.DataFrame, args: argparse.Namespace) -> list[dict]:
    src, dst, n = relabel(edges)
    G, nx_build_s = timed(lambda: _networkx_graph(src, dst, n))
    g, spd_build_s = timed(
        lambda: spd.Graph.from_pandas(
            pd.DataFrame({"src": src, "dst": dst}),
            pd.DataFrame({"id": np.arange(n)}),
            compute_stats=False,
        )
    )
    m = G.number_of_edges()
    scc = max(len(c) for c in nx.strongly_connected_components(G)) / n
    print(
        f"\n{name}: {n:,} nodes, {m:,} edges, largest SCC {scc:.1%} of nodes; "
        f"build networkx {nx_build_s:.1f}s, spiderpandas {spd_build_s:.2f}s"
    )
    has_out = np.flatnonzero(g.degree("out").to_numpy() > 0)
    has_in = np.flatnonzero(g.degree("in").to_numpy() > 0)

    rows = []
    for scheme, size, seed in itertools.product(args.targets, args.sizes, range(args.seeds)):
        rng = np.random.default_rng(seed)
        sources = rng.choice(has_out, size, replace=False).tolist()
        source_mask = np.zeros(n, dtype=bool)
        source_mask[sources] = True
        if scheme == "any":
            pool = has_in
        else:
            reached = g.distance_to(source_mask, direction="in").notna().to_numpy()
            pool = np.flatnonzero(reached & ~source_mask)
        targets = rng.choice(pool, min(size, len(pool)), replace=False).tolist()
        target_mask = np.zeros(n, dtype=bool)
        target_mask[targets] = True

        base = {"graph": name, "nodes": n, "edges": m, "largest_scc": scc}
        base |= {"target_scheme": scheme, "sources": size, "targets": len(targets)}
        base |= {"seed": seed}

        expected, full_s = timed(lambda: nx.betweenness_centrality_subset(G, sources, targets))
        rows.append(base | _row("networkx", n, m, 0.0, 0.0, full_s, full_s, True))

        scores, lazy_s = timed(lambda: betweenness_lazy(G, sources, targets))
        rows.append(
            base | _row("networkx lazy", n, m, 0.0, 0.0, lazy_s, full_s, agree(expected, scores))
        )

        keep, prune_s = timed(lambda: prune_networkx(G, sources, targets))
        scores, kept_m, copy_s, call_s = betweenness_on(G, keep, sources, targets)
        rows.append(
            base
            | _row(
                "networkx + prune",
                len(keep),
                kept_m,
                prune_s,
                copy_s,
                call_s,
                full_s,
                agree(expected, scores),
            )
        )

        on_path, prune_s = timed(lambda: g.path_nodes(source_mask, target_mask, engine=args.engine))
        keep = set(np.flatnonzero(on_path.to_numpy()).tolist())
        scores, kept_m, copy_s, call_s = betweenness_on(G, keep, sources, targets)
        rows.append(
            base
            | _row(
                "networkx + spd",
                len(keep),
                kept_m,
                prune_s,
                copy_s,
                call_s,
                full_s,
                agree(expected, scores),
            )
        )
        print(
            f"  {scheme} targets, |S|=|T|={size} seed {seed}: kept {len(keep) / n:.1%} of nodes, "
            f"{kept_m / max(m, 1):.1%} of edges; whole graph {full_s:.2f}s",
            flush=True,
        )
    return rows


def _networkx_graph(src: np.ndarray, dst: np.ndarray, n: int) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(src.tolist(), dst.tolist(), strict=True))
    return G


def _row(
    route: str,
    kept_nodes: int,
    kept_edges: int,
    prune_s: float,
    copy_s: float,
    call_s: float,
    full_s: float,
    agrees: bool,
) -> dict:
    total = prune_s + copy_s + call_s
    return {
        "route": route,
        "kept_nodes": kept_nodes,
        "kept_edges": kept_edges,
        "prune_s": prune_s,
        "copy_s": copy_s,
        "betweenness_s": call_s,
        "total_s": total,
        "speedup": full_s / total,
        "agrees": agrees,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--elliptic", help="folder holding elliptic_txs_edgelist.csv")
    parser.add_argument("--edge-list", nargs="*", default=[], help="real graphs to compare on")
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--nodes", type=int, default=20_000, help="synthetic graph nodes")
    parser.add_argument("--edges", type=int, default=100_000, help="synthetic graph edges")
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 100], help="|S| = |T|")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--targets", nargs="+", choices=["any", "reachable"], default=["any", "reachable"]
    )
    parser.add_argument("--engine", default=None)
    parser.add_argument("--csv", help="write per-run results to this path")
    args = parser.parse_args()

    graphs: list[tuple[str, Callable[[], pd.DataFrame]]] = []
    if not args.no_synthetic:
        rng = np.random.default_rng(0)
        graphs.append(
            (f"power-law {args.edges:,}", lambda: power_law_edges(args.nodes, args.edges, 2.5, rng))
        )
    if args.elliptic:
        graphs.append(("elliptic", lambda: load_elliptic(args.elliptic)))
    for path in args.edge_list:
        graphs.append((Path(path).name.split(".")[0], lambda path=path: load_edge_list(path)))

    rows = []
    for name, load in graphs:
        rows.extend(run_graph(name, load(), args))
    results = pd.DataFrame(rows)
    if args.csv:
        results.to_csv(args.csv, index=False)

    if not results["agrees"].all():
        print("\nWARNING: a pruned route disagreed with the whole-graph result")
    keys = ["graph", "target_scheme", "sources", "route"]
    summary = results.groupby(keys, sort=False).agg(
        kept_nodes=("kept_nodes", "mean"),
        prune_s=("prune_s", "median"),
        copy_s=("copy_s", "median"),
        betweenness_s=("betweenness_s", "median"),
        total_s=("total_s", "median"),
        speedup=("speedup", "median"),
    )
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nmedian over seeds; speedup is whole-graph time / route total")
        print(summary.to_string())


if __name__ == "__main__":
    main()
