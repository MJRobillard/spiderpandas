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
def _per_candidate(indptr, indices, is_anchor, candidates, limit):  # type: ignore[no-untyped-def]
    n = is_anchor.shape[0]
    # stamp[v] == search id marks v as visited by the current search, so no
    # O(n) reset is needed between searches.
    stamp = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int64)
    distance = np.full(candidates.shape[0], -1, dtype=np.int64)
    scanned = 0
    for c in range(candidates.shape[0]):
        v = candidates[c]
        if is_anchor[v]:
            distance[c] = 0
            continue
        search = c + 1
        stamp[v] = search
        queue[0] = v
        head = 0
        tail = 1
        layer = 0
        found = False
        while head < tail and layer < limit and not found:
            layer += 1
            end = tail
            while head < end and not found:
                u = queue[head]
                head += 1
                for j in range(indptr[u], indptr[u + 1]):
                    w = indices[j]
                    scanned += 1
                    if stamp[w] != search:
                        if is_anchor[w]:
                            distance[c] = layer
                            found = True
                            break
                        stamp[w] = search
                        queue[tail] = w
                        tail += 1
    return distance, scanned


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
    is_anchor: BoolArray,
    candidates: IndexArray,
    max_hops: int | None = None,
) -> CandidateResult:
    """Compiled counterpart of :func:`numpy_engine.per_candidate_bfs`.

    Each search stops the moment it discovers an anchor, mid-layer, which is
    the strongest form of the per-candidate strategy. It therefore reads at
    most as many entries as the numpy version, usually fewer.
    """
    candidate_array: npt.NDArray[np.int64] = np.ascontiguousarray(candidates, dtype=np.int64)
    distance, scanned = _per_candidate(
        indptr,
        indices,
        np.ascontiguousarray(is_anchor),
        candidate_array,
        _limit(max_hops, len(is_anchor)),
    )
    return CandidateResult(distance=distance, edges_scanned=int(scanned))


ENGINE = Engine("numba", multi_source_bfs, per_candidate_bfs)
