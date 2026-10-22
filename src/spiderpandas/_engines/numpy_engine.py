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
    DistanceArray,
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
    target: DistanceArray,
    candidates: IndexArray,
    max_hops: int | None = None,
    forward_hops: int | None = None,
    reach_only: bool = False,
) -> CandidateResult:
    """Search separately from each candidate toward labeled nodes.

    `target` holds known distances to the anchors: 0 on the anchors
    themselves, or the labels of a backward search of depth ``h``, which are
    exact up to ``h``. A candidate's distance is the smallest
    ``layer + target[w]`` over the nodes ``w`` its search reaches, so a search
    stops as soon as no deeper layer can improve on it. Each search expands
    whole layers.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSR structure; row ``v`` lists the nodes one hop from ``v``.
    target : numpy.ndarray of int64
        Known distance from each node to the anchors, or ``UNREACHED``.
    candidates : numpy.ndarray of int
        Positions to search from.
    max_hops : int, optional
        Largest total distance reported; farther candidates are
        ``UNREACHED``. ``None`` means unlimited.
    forward_hops : int, optional
        Largest number of layers each search expands; defaults to
        `max_hops`. After a backward search of depth ``h``, ``max_hops - h``
        layers suffice.
    reach_only : bool, default False
        Stop at the first labeled node found. The reported distance is then
        only an upper bound, but whether it is within `max_hops` is exact,
        which is all a reach query needs.

    Returns
    -------
    CandidateResult
    """
    total = len(target) if max_hops is None else max_hops
    depth = total if forward_hops is None else forward_hops
    distance = np.full(len(candidates), UNREACHED, dtype=np.int64)
    edges_scanned = 0
    for i, v in enumerate(np.asarray(candidates)):
        best = int(target[v]) if target[v] != UNREACHED else total + 1
        seen: npt.NDArray[np.integer] = np.array([v])
        frontier = seen
        layer = 0
        while layer < depth and layer + 1 < best and len(frontier):
            reached = neighbors(indptr, indices, frontier)
            edges_scanned += len(reached)
            layer += 1
            frontier = np.setdiff1d(np.unique(reached), seen, assume_unique=True)
            known = target[frontier]
            known = known[known != UNREACHED]
            if len(known):
                best = min(best, layer + int(known.min()))
                if reach_only:
                    break
            seen = np.union1d(seen, frontier)
        if best <= total:
            distance[i] = best
    return CandidateResult(distance=distance, edges_scanned=edges_scanned)


ENGINE = Engine("numpy", multi_source_bfs, per_candidate_bfs)
