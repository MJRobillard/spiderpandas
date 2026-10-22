"""Compiled engine: Numba kernels written as plain loops.

Single-threaded on purpose, so that comparisons against other single-threaded
implementations measure algorithms rather than core counts. Kernels compile on
first use and are cached on disk afterwards.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit

from spiderpandas._engines.base import (
    BoolArray,
    CandidateResult,
    CountResult,
    DistanceArray,
    Engine,
    IndexArray,
    SearchResult,
)


@njit(cache=True)
def _multi_source(indptr, indices, sources, limit):  # type: ignore[no-untyped-def]
    n = sources.shape[0]
    distance = np.full(n, -1, dtype=np.int64)  # -1 is base.UNREACHED
    frontier = np.empty(n, dtype=np.int64)
    following = np.empty(n, dtype=np.int64)
    size = 0
    for v in range(n):
        if sources[v]:
            distance[v] = 0
            frontier[size] = v
            size += 1
    scanned = 0
    layer = 0
    while layer < limit and size > 0:
        layer += 1
        grown = 0
        for i in range(size):
            u = frontier[i]
            for j in range(indptr[u], indptr[u + 1]):
                w = indices[j]
                scanned += 1
                if distance[w] == -1:
                    distance[w] = layer
                    following[grown] = w
                    grown += 1
        frontier, following = following, frontier
        size = grown
    return distance, scanned, layer


@njit(cache=True)
def _per_candidate(indptr, indices, target, candidates, total, depth, reach_only):  # type: ignore[no-untyped-def]
    n = target.shape[0]
    # stamp[v] == search id marks v as visited by the current search, so no
    # O(n) reset is needed between searches.
    stamp = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    distance = np.full(candidates.shape[0], -1, dtype=np.int64)
    scanned = 0
    for c in range(candidates.shape[0]):
        v = candidates[c]
        best = target[v] if target[v] >= 0 else total + 1
        search = c + 1
        stamp[v] = search
        queue[0] = v
        head = 0
        tail = 1
        layer = 0
        settled = False
        # A node first seen in layer L gives distance >= L, so stop once the
        # next layer cannot beat the best distance found.
        while head < tail and layer < depth and layer + 1 < best and not settled:
            layer += 1
            end = tail
            while head < end and not settled:
                u = queue[head]
                head += 1
                for j in range(indptr[u], indptr[u + 1]):
                    w = indices[j]
                    scanned += 1
                    if stamp[w] != search:
                        stamp[w] = search
                        if target[w] >= 0 and layer + target[w] < best:
                            best = layer + target[w]
                            # Nothing in this layer or later beats a label of 0; a reach
                            # query only needs one labeled node within the budget.
                            if target[w] == 0 or reach_only:
                                settled = True
                                break
                        queue[tail] = w
                        tail += 1
        if best <= total:
            distance[c] = best
    return distance, scanned


@njit(cache=True)
def _count_from_anchors(indptr, indices, anchors, limits, n):  # type: ignore[no-untyped-def]
    n_limits = limits.shape[0]
    deepest = limits[n_limits - 1]
    counts = np.zeros((n, n_limits), dtype=np.int64)
    stamp = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    scanned = 0
    for c in range(anchors.shape[0]):
        s = anchors[c]
        search = c + 1
        stamp[s] = search
        queue[0] = s
        head = 0
        tail = 1
        layer = 0
        for j in range(n_limits):
            counts[s, j] += 1
        while head < tail and layer < deepest:
            layer += 1
            first = 0  # limits[first:] are the limits this layer is within
            while limits[first] < layer:
                first += 1
            end = tail
            while head < end:
                u = queue[head]
                head += 1
                for e in range(indptr[u], indptr[u + 1]):
                    w = indices[e]
                    scanned += 1
                    if stamp[w] != search:
                        stamp[w] = search
                        for j in range(first, n_limits):
                            counts[w, j] += 1
                        queue[tail] = w
                        tail += 1
    return counts, scanned


@njit(cache=True)
def _count_from_candidates(indptr, indices, is_anchor, candidates, limits):  # type: ignore[no-untyped-def]
    n = is_anchor.shape[0]
    n_limits = limits.shape[0]
    deepest = limits[n_limits - 1]
    counts = np.zeros((candidates.shape[0], n_limits), dtype=np.int64)
    stamp = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    scanned = 0
    for c in range(candidates.shape[0]):
        v = candidates[c]
        search = c + 1
        stamp[v] = search
        queue[0] = v
        head = 0
        tail = 1
        layer = 0
        if is_anchor[v]:
            for j in range(n_limits):
                counts[c, j] += 1
        while head < tail and layer < deepest:
            layer += 1
            first = 0
            while limits[first] < layer:
                first += 1
            end = tail
            while head < end:
                u = queue[head]
                head += 1
                for e in range(indptr[u], indptr[u + 1]):
                    w = indices[e]
                    scanned += 1
                    if stamp[w] != search:
                        stamp[w] = search
                        if is_anchor[w]:
                            for j in range(first, n_limits):
                                counts[c, j] += 1
                        queue[tail] = w
                        tail += 1
    return counts, scanned


def _limit(max_hops: int | None, n: int) -> int:
    return n if max_hops is None else max_hops


def multi_source_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    sources: BoolArray,
    max_hops: int | None = None,
) -> SearchResult:
    """Compiled counterpart of :func:`numpy_engine.multi_source_bfs`.

    Reads exactly the same adjacency entries, so `edges_scanned` matches.
    """
    distance, scanned, layers = _multi_source(
        indptr, indices, np.ascontiguousarray(sources), _limit(max_hops, len(sources))
    )
    return SearchResult(distance=distance, edges_scanned=int(scanned), layers=int(layers))


def per_candidate_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    target: DistanceArray,
    candidates: IndexArray,
    max_hops: int | None = None,
    forward_hops: int | None = None,
    reach_only: bool = False,
) -> CandidateResult:
    """Compiled counterpart of :func:`numpy_engine.per_candidate_bfs`.

    A search stops the moment it discovers an anchor, mid-layer, which is the
    strongest form of the per-candidate strategy. It therefore reads at most
    as many entries as the numpy version, usually fewer.
    """
    total = _limit(max_hops, len(target))
    candidate_array: npt.NDArray[np.int64] = np.ascontiguousarray(candidates, dtype=np.int64)
    distance, scanned = _per_candidate(
        indptr,
        indices,
        np.ascontiguousarray(target, dtype=np.int64),
        candidate_array,
        total,
        total if forward_hops is None else forward_hops,
        reach_only,
    )
    return CandidateResult(distance=distance, edges_scanned=int(scanned))


def count_from_anchors(
    indptr: IndexArray,
    indices: IndexArray,
    anchors: IndexArray,
    limits: IndexArray,
    n_nodes: int,
) -> CountResult:
    """Compiled counterpart of :func:`numpy_engine.count_from_anchors`."""
    counts, scanned = _count_from_anchors(
        indptr,
        indices,
        np.ascontiguousarray(anchors, dtype=np.int64),
        np.ascontiguousarray(limits, dtype=np.int64),
        n_nodes,
    )
    return CountResult(counts=counts, edges_scanned=int(scanned))


def count_from_candidates(
    indptr: IndexArray,
    indices: IndexArray,
    is_anchor: BoolArray,
    candidates: IndexArray,
    limits: IndexArray,
) -> CountResult:
    """Compiled counterpart of :func:`numpy_engine.count_from_candidates`."""
    counts, scanned = _count_from_candidates(
        indptr,
        indices,
        np.ascontiguousarray(is_anchor),
        np.ascontiguousarray(candidates, dtype=np.int64),
        np.ascontiguousarray(limits, dtype=np.int64),
    )
    return CountResult(counts=counts, edges_scanned=int(scanned))


ENGINE = Engine(
    "numba", multi_source_bfs, per_candidate_bfs, count_from_anchors, count_from_candidates
)
