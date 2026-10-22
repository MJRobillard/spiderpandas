"""Reference engine: vectorized numpy kernels.

Always available. Work is batched per frontier, so interpreter overhead is paid
once per hop for the multi-source search, but once per candidate per hop for
the per-candidate search.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from spiderpandas._engines.base import (
    UNREACHED,
    BoolArray,
    CandidateResult,
    Engine,
    IndexArray,
    SearchResult,
)

# A frontier is deduplicated by sorting while it holds fewer than n / RATIO
# candidates, and by one linear scan of the distance array once it holds more.
DENSE_FRONTIER_RATIO = 32


def neighbors(indptr: IndexArray, indices: IndexArray, frontier: IndexArray) -> IndexArray:
    """Concatenate the CSR rows of every node in `frontier`, without a Python loop."""
    starts = indptr[frontier]
    counts = indptr[frontier + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return indices[:0]
    # Position j of the output reads indices[starts[r] + (j - first output slot of row r)].
    row_offset = np.repeat(starts - (np.cumsum(counts) - counts), counts)
    return indices[row_offset + np.arange(total)]


def multi_source_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    sources: BoolArray,
    max_hops: int | None = None,
) -> SearchResult:
    """Search outward from every source at once.

    Each node enters the frontier at most once, so each adjacency entry is
    read at most once and the total work is bounded by the number of edges.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSR structure; row ``v`` lists the nodes one hop from ``v``.
    sources : numpy.ndarray of bool
        Positional mask of the start nodes, which are at distance 0.
    max_hops : int, optional
        Stop after this many layers. ``None`` searches until the frontier
        empties.

    Returns
    -------
    SearchResult
    """
    distance = np.full(len(sources), UNREACHED, dtype=np.int64)
    frontier = np.flatnonzero(sources)
    distance[frontier] = 0
    limit = len(sources) if max_hops is None else max_hops
    edges_scanned = 0
    layer = 0
    dense_above = max(1, len(sources) // DENSE_FRONTIER_RATIO)
    while layer < limit and len(frontier):
        reached = neighbors(indptr, indices, frontier)
        edges_scanned += len(reached)
        layer += 1
        fresh = reached[distance[reached] == UNREACHED]
        if len(fresh) > dense_above:
            # Large frontier: mark, then scan the dense label array instead of sorting.
            distance[fresh] = layer
            frontier = np.flatnonzero(distance == layer)
        else:
            frontier = np.unique(fresh)
            distance[frontier] = layer
    return SearchResult(distance=distance, edges_scanned=edges_scanned, layers=layer)


def per_candidate_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    is_anchor: BoolArray,
    candidates: IndexArray,
    max_hops: int | None = None,
) -> CandidateResult:
    """Search separately from each candidate, stopping at the first anchor.

    Each search expands whole layers, so it reads every entry of the layer in
    which it first meets an anchor.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSR structure; row ``v`` lists the nodes one hop from ``v``.
    is_anchor : numpy.ndarray of bool
        Positional mask of the anchors.
    candidates : numpy.ndarray of int
        Positions to search from.
    max_hops : int, optional
        Give up after this many layers. ``None`` searches until the frontier
        empties.

    Returns
    -------
    CandidateResult
    """
    limit = len(is_anchor) if max_hops is None else max_hops
    distance = np.full(len(candidates), UNREACHED, dtype=np.int64)
    edges_scanned = 0
    for i, v in enumerate(np.asarray(candidates)):
        if is_anchor[v]:
            distance[i] = 0
            continue
        seen: npt.NDArray[np.integer] = np.array([v])
        frontier = seen
        for layer in range(1, limit + 1):
            reached = neighbors(indptr, indices, frontier)
            edges_scanned += len(reached)
            frontier = np.setdiff1d(np.unique(reached), seen, assume_unique=True)
            if not len(frontier):
                break
            if is_anchor[frontier].any():
                distance[i] = layer
                break
            seen = np.union1d(seen, frontier)
    return CandidateResult(distance=distance, edges_scanned=edges_scanned)


ENGINE = Engine("numpy", multi_source_bfs, per_candidate_bfs)
