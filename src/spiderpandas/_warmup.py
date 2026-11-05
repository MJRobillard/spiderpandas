"""Compile and cache the numba kernels before the first real query.

Numba compiles each kernel the first time it is called with a given set of
argument types, which takes 1.6 to 3 s, and writes the result to an on-disk
cache. Calling every query type once on a small graph fills that cache, so the
first real query only loads it. Run it where the cache will live: at install
time, while building a container image, or once on the robot::

    python -m spiderpandas

The cache is keyed to the machine's CPU, so warm it on the machine that will
run the queries. Set ``NUMBA_CACHE_DIR`` to put it somewhere writable when the
package directory is read-only.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from spiderpandas._config import option_context
from spiderpandas._engines import available_engines
from spiderpandas.graph import Graph, SearchDirection

_DIRECTIONS: tuple[SearchDirection, ...] = ("out", "in", "both")
_STRATEGIES = ("anchors", "candidates", "bidirectional")


def warmup(nodes: int = 20_000, seed: int = 0) -> float:
    """Run every query type once with the numba engine so its kernels are cached.

    Parameters
    ----------
    nodes : int, default 20000
        Size of the throwaway graph. It must be large enough for the planner to
        reach every kernel, including the pulled layers, which are priced only
        above 65,536 entries per layer; the default does.
    seed : int, default 0
        Seed of the graph.

    Returns
    -------
    float
        Seconds taken. About 3 s the first time on a machine, and a fraction of
        a second when the cache is already warm.

    Raises
    ------
    ImportError
        If numba is not installed.
    """
    if "numba" not in available_engines():
        raise ImportError('warmup requires numba; install it with pip install "spiderpandas[fast]"')
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    # Heavy-tailed, so that large frontiers occur and pulled layers run.
    weights = 1.0 / np.arange(1, nodes + 1) ** 0.8
    weights /= weights.sum()
    edges = pd.DataFrame(
        {
            "src": rng.choice(nodes, 8 * nodes, p=weights),
            "dst": rng.choice(nodes, 8 * nodes, p=weights),
        }
    )
    graph = Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(nodes)}))
    anchors = np.zeros(nodes, dtype=bool)
    anchors[rng.choice(nodes, nodes // 20, replace=False)] = True
    few = np.zeros(nodes, dtype=bool)
    few[rng.choice(nodes, 3, replace=False)] = True
    candidates = np.zeros(nodes, dtype=bool)
    candidates[rng.choice(nodes, nodes // 10, replace=False)] = True

    # Kernels are compiled per argument types, not per option, so one pass per
    # query type is enough; threads and replanning only reach extra kernels.
    for direction in _DIRECTIONS:
        for mask in (anchors, few):
            graph.distance_to(mask, direction=direction, engine="numba")
            graph.distance_to(mask, max_hops=3, direction=direction, engine="numba")
            graph.count_within(mask, 3, direction=direction, engine="numba")
            graph.count_within(mask, 3, candidates=candidates, direction=direction)
            graph.has_within(mask, 1, direction=direction, engine="numba")
            for subset in (None, candidates):
                for strategy in _STRATEGIES:
                    graph.has_within(
                        mask,
                        3,
                        candidates=subset,
                        direction=direction,
                        strategy=strategy,
                        engine="numba",
                    )
        prepared = graph.prepare_anchors(few, direction=direction)
        prepared.has_within(3, candidates=candidates)
        graph.path_nodes(few, anchors, max_hops=4, direction=direction, engine="numba")
    graph.features({"a": anchors, "b": few}, ks=(1, 3), counts=True)
    with option_context("compute.threads", 2, "planner.adaptive", True):
        for mask in (anchors, few):
            graph.has_within(mask, 3, candidates=candidates, engine="numba")
            graph.has_within(mask, 3, engine="numba")
            graph.count_within(mask, 3, engine="numba")
    return time.perf_counter() - start
