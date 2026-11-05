"""Library comparison: spiderpandas against igraph, networkit, rustworkx and NetworkX.

Every library gets its fastest available route to the same answers, and every
answer is checked against spiderpandas'. All runs are single-threaded
(networkit and rustworkx are pinned to one thread), queries are timed warm as
the best of ``--repeat`` runs, and one-off costs are reported separately:
``build`` converts the edge list into the library's graph, and ``setup`` is
per-query preparation such as attaching a virtual super-source to the anchors.

Workloads, for anchor sets of different sizes and shapes:

``reach``     is an anchor within k hops, for every node (``has_within``)
``distance``  hops to the nearest anchor, unlimited, for every node
``count``     distinct anchors within k hops, for every node (``count_within``)
``subset``    is an anchor within k hops, for 1,000 candidate nodes

A library without a suitable algorithm for a workload is reported as ``n/a``
rather than forced through a slower route.

Graphs are a synthetic power-law graph by default, plus any real graph given
as a whitespace-separated edge list (``src dst`` per line, ``#`` comments,
optionally gzipped), such as the directed graphs of the Stanford Large Network
Dataset Collection.

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/bench_libraries.py [--edge-list PATH ...] [--no-synthetic] \\
        [--libraries igraph scipy | all]

Only igraph and scipy run by default; ``--libraries all`` adds networkit,
rustworkx and NetworkX.
"""

from __future__ import annotations

import os

# Must be set before rustworkx is imported.
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import argparse  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Collection  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import spiderpandas as spd  # noqa: E402
from bench_direction import choose_anchors  # noqa: E402
from bench_load import power_law_edges  # noqa: E402


def load_edge_list(path: str) -> pd.DataFrame:
    """Read a whitespace-separated edge list as integer ``src``/``dst`` columns."""
    return pd.read_csv(
        path, sep=r"\s+", comment="#", header=None, names=["src", "dst"], dtype=np.int64
    )


LIBRARIES = [
    "spiderpandas",
    "igraph",
    "igraph per-anchor",
    "networkit",
    "scipy",
    "rustworkx",
    "networkx",
]
COMPETITORS = ["igraph", "networkit", "scipy", "rustworkx", "networkx"]
DEFAULT_COMPETITORS = ["igraph", "scipy"]


def add_libraries_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--libraries",
        nargs="+",
        choices=[*COMPETITORS, "all"],
        default=DEFAULT_COMPETITORS,
        help="libraries to compare against (default: igraph scipy)",
    )


def selected_libraries(args: argparse.Namespace) -> list[str]:
    return COMPETITORS if "all" in args.libraries else args.libraries


def best_of(fn: Callable[[], Any], repeat: int, slow: float = 10.0) -> tuple[Any, float]:
    """Run fn up to `repeat` times and keep the fastest; slow runs are not repeated."""
    best, result = float("inf"), None
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
        if best > slow:
            break
    return result, best


def best_of_query(
    fn: Callable[[], tuple[Any, float, float]], repeat: int, slow: float = 10.0
) -> tuple[Any, float, float]:
    """Like best_of for fn returning (result, query_s, setup_s): keep the fastest query.

    Setup time is excluded from the cutoff, so routes with a large setup cost
    still get every repeat; the setup reported is that of the fastest query.
    """
    best: tuple[Any, float, float] | None = None
    for _ in range(repeat):
        run = fn()
        if best is None or run[1] < best[1]:
            best = run
        if best[1] > slow:
            break
    assert best is not None
    return best


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def layers_to_distance(layers: list[list[int]], n: int, offset: int = 0) -> np.ndarray:
    distance = np.full(n, -1, dtype=np.int64)
    for depth, layer in enumerate(layers):
        nodes = np.asarray(layer, dtype=np.int64)
        nodes = nodes[nodes < n]
        distance[nodes] = depth - offset
    return distance


class Libraries:
    """Each library's graph, built once from the same relabeled edge list."""

    def __init__(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        n: int,
        networkx_max_edges: int,
        libraries: Collection[str] = COMPETITORS,
    ):
        self.n = n
        self.build: dict[str, float] = {}
        self.ig = self.nkg = self.rxr = self.sp = self.nxr = None
        self.nk = self.rx = None

        if "igraph" in libraries:
            import igraph as ig

            self.ig, self.build["igraph"] = timed(
                lambda: ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=True)
            )

        if "networkit" in libraries:
            import networkit as nk

            nk.setNumberOfThreads(1)
            self.nk = nk

            # addEdges segfaults on int32 input, which compact graphs hand it.
            nk_src, nk_dst = src.astype(np.uint64), dst.astype(np.uint64)

            def networkit_graph() -> Any:
                g = nk.Graph(n, directed=True)
                g.addEdges((nk_src, nk_dst))
                return g

            self.nkg, self.build["networkit"] = timed(networkit_graph)

        if "rustworkx" in libraries:
            import rustworkx as rx

            self.rx = rx

            def rustworkx_reversed() -> Any:
                g = rx.PyDiGraph()
                g.add_nodes_from(range(n))
                g.extend_from_edge_list(list(zip(dst.tolist(), src.tolist(), strict=True)))
                return g

            # Searches from the anchors walk edges backward, so rustworkx gets the reversed graph.
            self.rxr, self.build["rustworkx"] = timed(rustworkx_reversed)

        if "scipy" in libraries:

            def scipy_reversed() -> Any:
                from scipy.sparse import csr_matrix

                # Row = dst, column = src: a search along rows walks edges backward.
                return csr_matrix((np.ones(len(src)), (dst, src)), shape=(n, n))

            self.sp, self.build["scipy"] = timed(scipy_reversed)

        if "networkx" in libraries and len(src) <= networkx_max_edges:
            import networkx as nx

            def networkx_reversed() -> Any:
                g = nx.DiGraph()
                g.add_nodes_from(range(n))
                g.add_edges_from(zip(dst.tolist(), src.tolist(), strict=True))
                return g

            self.nxr, self.build["networkx"] = timed(networkx_reversed)

    # -- igraph: virtual super-source z with edges anchor -> z ---------------

    def _with_igraph_source(self, anchors: np.ndarray, query: Callable[[int], Any]) -> Any:
        z = self.n
        start = time.perf_counter()
        self.ig.add_vertices(1)
        self.ig.add_edges([(int(a), z) for a in np.flatnonzero(anchors)])
        attach = time.perf_counter() - start
        try:
            result, query_s = timed(lambda: query(z))
        finally:
            start = time.perf_counter()
            self.ig.delete_vertices(z)
            detach = time.perf_counter() - start
        return result, query_s, attach + detach

    def igraph_reach(self, anchors: np.ndarray, k: int) -> Any:
        def query(z: int) -> np.ndarray:
            within = np.zeros(self.n, dtype=bool)
            reached = np.asarray(self.ig.neighborhood(z, order=k + 1, mode="in"), dtype=np.int64)
            within[reached[reached < self.n]] = True
            return within

        return self._with_igraph_source(anchors, query)

    def igraph_reach_per_anchor(self, anchors: np.ndarray, k: int) -> np.ndarray:
        """Union of each anchor's k-hop in-neighborhood: no graph mutation needed."""
        within = np.zeros(self.n, dtype=bool)
        for ball in self.ig.neighborhood(np.flatnonzero(anchors).tolist(), order=k, mode="in"):
            within[ball] = True
        return within

    def igraph_distance(self, anchors: np.ndarray) -> Any:
        def query(z: int) -> np.ndarray:
            vids, starts, _ = self.ig.bfs(z, mode="in")
            layers = [vids[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]
            return layers_to_distance(layers, self.n, offset=1)

        return self._with_igraph_source(anchors, query)

    def igraph_count(self, anchors: np.ndarray, k: int) -> np.ndarray:
        balls = self.ig.neighborhood(np.flatnonzero(anchors).tolist(), order=k, mode="in")
        flat = np.fromiter((v for ball in balls for v in ball), dtype=np.int64)
        return np.bincount(flat, minlength=self.n)

    def igraph_subset(self, anchors: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        balls = self.ig.neighborhood(candidates.tolist(), order=k, mode="out")
        return np.array([bool(anchors[ball].any()) for ball in balls])

    # -- networkit: reverse BFS from a super-source z with edges anchor -> z --

    def networkit_distance(self, anchors: np.ndarray) -> Any:
        g, nk = self.nkg, self.nk
        start = time.perf_counter()
        z = g.addNode()
        sources = np.flatnonzero(anchors)
        g.addEdges((sources, np.full(len(sources), z)))
        attach = time.perf_counter() - start
        try:
            bfs = nk.distance.ReverseBFS(g, z, storePaths=False)
            _, query_s = timed(bfs.run)
            distance = np.asarray(bfs.getDistances()[: self.n])
        finally:
            start = time.perf_counter()
            g.removeNode(z)
            detach = time.perf_counter() - start
        finite = distance < np.finfo(float).max / 2
        out = np.full(self.n, -1, dtype=np.int64)
        out[finite] = distance[finite].astype(np.int64) - 1
        return out, query_s, attach + detach

    # -- scipy: multi-source Dijkstra on unit weights, optionally depth-limited --

    def scipy_distance(self, anchors: np.ndarray, limit: float = np.inf) -> np.ndarray:
        from scipy.sparse.csgraph import dijkstra

        dist = dijkstra(
            self.sp,
            directed=True,
            indices=np.flatnonzero(anchors),
            unweighted=True,
            limit=limit,
            min_only=True,
        )
        out = np.full(self.n, -1, dtype=np.int64)
        finite = np.isfinite(dist)
        out[finite] = dist[finite].astype(np.int64)
        return out

    # -- rustworkx and NetworkX: multi-source BFS layers ---------------------

    def rustworkx_layers(self, anchors: np.ndarray) -> list[list[int]]:
        return self.rx.digraph_bfs_layers(self.rxr, np.flatnonzero(anchors).tolist())

    def networkx_layers(self, anchors: np.ndarray, k: int | None) -> list[list[int]]:
        import networkx as nx

        layers = []
        for depth, layer in enumerate(nx.bfs_layers(self.nxr, np.flatnonzero(anchors).tolist())):
            if k is not None and depth > k:
                break
            layers.append(layer)
        return layers

    def networkx_count(self, anchors: np.ndarray, k: int) -> np.ndarray:
        import networkx as nx

        counts = np.zeros(self.n, dtype=np.int64)
        for s in np.flatnonzero(anchors).tolist():
            reached = nx.single_source_shortest_path_length(self.nxr, s, cutoff=k)
            counts[np.fromiter(reached, dtype=np.int64)] += 1
        return counts

    def networkx_subset(self, anchors: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
        import networkx as nx

        forward = self.nxr.reverse(copy=False)
        hits = []
        for v in candidates.tolist():
            reached = nx.single_source_shortest_path_length(forward, v, cutoff=k)
            hits.append(bool(anchors[np.fromiter(reached, dtype=np.int64)].any()))
        return np.array(hits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--edge-list", nargs="*", default=[], help="real graphs to compare on")
    parser.add_argument("--no-synthetic", action="store_true", help="skip the synthetic graph")
    parser.add_argument("--nodes", type=int, default=1_000_000, help="synthetic graph")
    parser.add_argument("--edges", type=int, default=10_000_000, help="synthetic graph")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--networkx-max-edges", type=int, default=6_000_000)
    parser.add_argument("--networkx-max-anchors", type=int, default=2_000)
    parser.add_argument("--csv", help="write all measurements to this path")
    parser.add_argument("--seed", type=int, default=0)
    add_libraries_argument(parser)
    args = parser.parse_args()
    use = selected_libraries(args)

    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []

    graphs: list[tuple[str, Callable[[], pd.DataFrame]]] = []
    if not args.no_synthetic:
        graphs.append(
            (
                "synthetic",
                lambda: power_law_edges(
                    args.nodes, args.edges, 2.5, np.random.default_rng(args.seed)
                ),
            )
        )
    for path in args.edge_list:
        graphs.append((Path(path).name.split(".")[0], lambda path=path: load_edge_list(path)))

    for name, load in graphs:
        edges = load()
        g, spd_build = timed(lambda: spd.Graph.from_pandas(edges))
        coo = g.out_csr.tocoo()
        src, dst = coo.row.astype(np.int64), coo.col.astype(np.int64)
        n = g.n_nodes
        libs = Libraries(src, dst, n, args.networkx_max_edges, use)
        builds = {"spiderpandas": spd_build, **libs.build}
        print(f"\n{name}: {n:,} nodes, {len(src):,} distinct edges")
        print("  build: " + ", ".join(f"{lib} {s:.1f}s" for lib, s in builds.items()))
        for lib, seconds in builds.items():
            rows.append({"dataset": name, "workload": "build", "library": lib, "query_s": seconds})

        # Compile numba kernels outside the timed region.
        g.has_within(np.zeros(n, dtype=bool), 1, engine="numba")
        g.count_within(np.zeros(n, dtype=bool), 1, engine="numba")

        for scheme, p in [("uniform", 0.001), ("uniform", 0.01), ("hubs", 0.001)]:
            anchors = choose_anchors(g, scheme, max(1, int(p * n)), rng)
            candidates = np.sort(rng.choice(n, min(1_000, n), replace=False))
            candidate_mask = np.zeros(n, dtype=bool)
            candidate_mask[candidates] = True
            nx_ok = libs.nxr is not None and anchors.sum() <= args.networkx_max_anchors

            def record(workload: str, k: Any, lib: str, query_s: Any, setup_s: float = 0.0) -> None:
                rows.append(
                    {
                        "dataset": name,
                        "anchors": f"{scheme} {p:.1%}",
                        "workload": workload,
                        "k": k,
                        "library": lib,
                        "query_s": query_s,
                        "setup_s": setup_s,
                    }
                )

            for k in (2, 3):
                truth, t = best_of(lambda: g.has_within(anchors, k).to_numpy(), args.repeat)
                record("reach", k, "spiderpandas", t)
                if libs.ig is not None:
                    within, q, setup = best_of_query(
                        lambda: libs.igraph_reach(anchors, k), args.repeat
                    )
                    assert np.array_equal(within, truth)
                    record("reach", k, "igraph", q, setup)
                    within, t = best_of(
                        lambda: libs.igraph_reach_per_anchor(anchors, k), args.repeat
                    )
                    assert np.array_equal(within, truth)
                    record("reach", k, "igraph per-anchor", t)
                if libs.nkg is not None:
                    dist, q, setup = best_of_query(
                        lambda: libs.networkit_distance(anchors), args.repeat
                    )
                    assert np.array_equal((dist >= 0) & (dist <= k), truth)
                    record("reach", k, "networkit", q, setup)
                if libs.sp is not None:
                    dist, t = best_of(lambda: libs.scipy_distance(anchors, limit=k), args.repeat)
                    assert np.array_equal(dist >= 0, truth)
                    record("reach", k, "scipy", t)
                if libs.rxr is not None:
                    layers, t = best_of(lambda: libs.rustworkx_layers(anchors), args.repeat)
                    reached = layers_to_distance(layers, n)
                    assert np.array_equal((reached >= 0) & (reached <= k), truth)
                    record("reach", k, "rustworkx", t)
                if libs.nxr is not None:
                    layers, t = best_of(lambda: libs.networkx_layers(anchors, k), args.repeat)
                    assert np.array_equal(layers_to_distance(layers, n) >= 0, truth)
                    record("reach", k, "networkx", t)

            distance = g.distance_to(anchors).fillna(-1).to_numpy(dtype=np.int64)
            truth, t = best_of(lambda: g.distance_to(anchors), args.repeat)
            record("distance", None, "spiderpandas", t)
            if libs.ig is not None:
                dist, q, setup = best_of_query(lambda: libs.igraph_distance(anchors), args.repeat)
                assert np.array_equal(dist, distance)
                record("distance", None, "igraph", q, setup)
            if libs.nkg is not None:
                dist, q, setup = best_of_query(
                    lambda: libs.networkit_distance(anchors), args.repeat
                )
                assert np.array_equal(dist, distance)
                record("distance", None, "networkit", q, setup)
            if libs.sp is not None:
                dist, t = best_of(lambda: libs.scipy_distance(anchors), args.repeat)
                assert np.array_equal(dist, distance)
                record("distance", None, "scipy", t)
            if libs.rxr is not None:
                layers, t = best_of(lambda: libs.rustworkx_layers(anchors), args.repeat)
                assert np.array_equal(layers_to_distance(layers, n), distance)
                record("distance", None, "rustworkx", t)
            if libs.nxr is not None:
                layers, t = best_of(lambda: libs.networkx_layers(anchors, None), args.repeat)
                assert np.array_equal(layers_to_distance(layers, n), distance)
                record("distance", None, "networkx", t)

            k = 2
            truth, t = best_of(lambda: g.count_within(anchors, k).to_numpy(), args.repeat)
            record("count", k, "spiderpandas", t)
            if libs.ig is not None:
                counts, t = best_of(lambda: libs.igraph_count(anchors, k), args.repeat)
                assert np.array_equal(counts, truth)
                record("count", k, "igraph", t)
            for lib in ("networkit", "scipy", "rustworkx"):
                if lib in use:
                    record("count", k, lib, "n/a")
            if nx_ok:
                counts, t = best_of(lambda: libs.networkx_count(anchors, k), args.repeat)
                assert np.array_equal(counts, truth)
                record("count", k, "networkx", t)

            k = 3
            truth, t = best_of(
                lambda: g.has_within(anchors, k, candidates=candidate_mask).to_numpy(),
                args.repeat,
            )
            record("subset", k, "spiderpandas", t)
            if libs.ig is not None:
                hits, t = best_of(lambda: libs.igraph_subset(anchors, candidates, k), args.repeat)
                assert np.array_equal(hits, truth)
                record("subset", k, "igraph", t)
            for lib in ("networkit", "scipy", "rustworkx"):
                if lib in use:
                    record("subset", k, lib, "n/a")
            if libs.nxr is not None:
                hits, t = best_of(lambda: libs.networkx_subset(anchors, candidates, k), args.repeat)
                assert np.array_equal(hits, truth)
                record("subset", k, "networkx", t)
            print(f"  {scheme} {p:.1%} anchors: all libraries agree", flush=True)

    table = pd.DataFrame(rows)
    if args.csv:
        table.to_csv(args.csv, index=False)
    queries = table[table["workload"] != "build"].copy()
    pivot_columns = set(queries["library"])
    queries["k"] = queries["k"].map(lambda k: "all" if pd.isna(k) else str(int(k)))
    queries["query_s"] = queries["query_s"].map(lambda x: x if isinstance(x, str) else f"{x:.3f}")
    pivot = queries.pivot_table(
        index=["dataset", "anchors", "workload", "k"],
        columns="library",
        values="query_s",
        aggfunc="first",
    ).reindex(columns=[lib for lib in LIBRARIES if lib in pivot_columns])
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print("\nquery seconds (setup excluded; see CSV)")
        print(pivot.fillna("-").to_string())


if __name__ == "__main__":
    main()
