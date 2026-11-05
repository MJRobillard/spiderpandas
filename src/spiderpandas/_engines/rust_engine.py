"""Search kernels compiled ahead of time from Rust (the ``spider_rust`` package).

A port of the numba engine's serial kernels. The extension reads int32 CSR
arrays straight from the buffer protocol and needs no numpy at build or run
time; this module is the numpy-facing glue. Each CSR is checked once per array
object (:func:`_rs.validate_csr`) before the search reads it unchecked.

Limits of this engine, which falls back to the numba engine (or numpy without
it) for the call in question:

- Index arrays must be contiguous int32, which every graph below 2**31 nodes
  and entries has (see ``Graph._compact``).

It ignores `threads`: searches are single-threaded.
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np
from spider_rust import _core as _rs

from spiderpandas._engines.base import (
    UNREACHED,
    BoolArray,
    CandidateResult,
    CountResult,
    DistanceArray,
    Engine,
    IndexArray,
    SearchResult,
    Workspace,
    source_positions,
)

GATE = 64
MIN_SWITCH_ENTRIES = 1 << 16

# CSR pairs already validated: (id, weak reference) per array, so a recycled id
# never counts as a hit.
_validated: dict[tuple[int, int], tuple[Any, Any]] = {}


def _fallback() -> Engine:
    from spiderpandas._engines import get_engine

    try:
        return get_engine("numba")
    except ImportError:
        return get_engine("numpy")


def _usable(*arrays: IndexArray) -> bool:
    return all(a.dtype == np.int32 and a.flags.c_contiguous for a in arrays)


def _check(indptr: IndexArray, indices: IndexArray) -> None:
    key = (id(indptr), id(indices))
    hit = _validated.get(key)
    if hit is not None and hit[0]() is indptr and hit[1]() is indices:
        return
    _rs.validate_csr(indptr, indices)
    if len(_validated) >= 64:
        _validated.clear()
    _validated[key] = (weakref.ref(indptr), weakref.ref(indices))


def _limit(max_hops: int | None, n: int) -> int:
    return n if max_hops is None else max_hops


def multi_source_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    sources: IndexArray | BoolArray,
    max_hops: int | None = None,
    workspace: Workspace | None = None,
    max_entries: int | None = None,
    transpose: tuple[IndexArray, IndexArray] | None = None,
    threads: int = 1,
) -> SearchResult:
    """Rust counterpart of :func:`numba_engine.multi_source_bfs`, single-threaded."""
    if not _usable(indptr, indices) or (transpose is not None and not _usable(*transpose)):
        return _fallback().multi_source_bfs(
            indptr, indices, sources, max_hops, workspace, max_entries, transpose, threads
        )
    _check(indptr, indices)
    if transpose is not None:
        _check(*transpose)
    n = len(indptr) - 1
    if workspace is None:
        distance = np.full(n, UNREACHED, dtype=np.int64)
        order = np.empty(n, dtype=np.int64)
    else:
        if workspace.labeled:
            workspace.reset_labels()
        if workspace.labels is None or workspace.order is None:
            workspace.labels = np.full(n, UNREACHED, dtype=np.int64)
            workspace.order = np.empty(n, dtype=np.int64)
        distance, order = workspace.labels, workspace.order
    bits = None
    if transpose is not None:
        size = 2 * ((n + 63) // 64)
        if workspace is None:
            bits = np.empty(size, dtype=np.int64)
        else:
            if workspace.bits is None or workspace.bits.size != size:
                workspace.bits = np.empty(size, dtype=np.int64)
            bits = workspace.bits
    scanned, layers, truncated, labeled, pulled = _rs.multi_source_bfs(
        indptr,
        indices,
        source_positions(sources),
        distance,
        order,
        _limit(max_hops, n),
        -1 if max_entries is None else max_entries,
        None if transpose is None else transpose[0],
        None if transpose is None else transpose[1],
        bits,
    )
    if workspace is not None:
        workspace.labeled = -1 if pulled else labeled
    return SearchResult(
        distance=distance, edges_scanned=scanned, layers=layers, truncated=bool(truncated)
    )


def per_candidate_bfs(
    indptr: IndexArray,
    indices: IndexArray,
    target: DistanceArray,
    candidates: IndexArray,
    max_hops: int | None = None,
    forward_hops: int | None = None,
    reach_only: bool = False,
    workspace: Workspace | None = None,
    threads: int = 1,
) -> CandidateResult:
    """Rust counterpart of :func:`numba_engine.per_candidate_bfs`, single-threaded."""
    if not _usable(indptr, indices):
        return _fallback().per_candidate_bfs(
            indptr,
            indices,
            target,
            candidates,
            max_hops,
            forward_hops,
            reach_only,
            workspace,
            threads,
        )
    _check(indptr, indices)
    n = len(target)
    total = _limit(max_hops, n)
    depth = total if forward_hops is None else forward_hops
    candidate_array = np.ascontiguousarray(candidates, dtype=np.int64)
    if workspace is None:
        workspace = Workspace(n)
    if workspace.stamp is None or workspace.queue is None:
        workspace.stamp = np.zeros(n, dtype=np.int64)
        workspace.queue = np.empty(n, dtype=np.int64)
    first = workspace.searches
    workspace.searches += len(candidate_array)
    distance = np.full(len(candidate_array), UNREACHED, dtype=np.int64)
    scanned = _rs.per_candidate(
        indptr,
        indices,
        np.ascontiguousarray(target, dtype=np.int64),
        candidate_array,
        total,
        depth,
        reach_only,
        workspace.stamp,
        workspace.queue,
        first,
        distance,
    )
    return CandidateResult(distance=distance, edges_scanned=scanned)


def count_from_anchors(
    indptr: IndexArray,
    indices: IndexArray,
    anchors: IndexArray,
    limits: IndexArray,
    n_nodes: int,
) -> CountResult:
    """Rust counterpart of :func:`numba_engine.count_from_anchors`."""
    if not _usable(indptr, indices):
        return _fallback().count_from_anchors(indptr, indices, anchors, limits, n_nodes)
    _check(indptr, indices)
    limit_array = np.ascontiguousarray(limits, dtype=np.int64)
    counts = np.zeros((n_nodes, len(limit_array)), dtype=np.int64)
    scanned = _rs.count_from_anchors(
        indptr,
        indices,
        np.ascontiguousarray(anchors, dtype=np.int64),
        limit_array,
        counts.reshape(-1),
    )
    return CountResult(counts=counts, edges_scanned=scanned)


def count_from_candidates(
    indptr: IndexArray,
    indices: IndexArray,
    is_anchor: BoolArray,
    candidates: IndexArray,
    limits: IndexArray,
    threads: int = 1,
) -> CountResult:
    """Rust counterpart of :func:`numba_engine.count_from_candidates`, single-threaded."""
    if not _usable(indptr, indices):
        return _fallback().count_from_candidates(
            indptr, indices, is_anchor, candidates, limits, threads
        )
    _check(indptr, indices)
    candidate_array = np.ascontiguousarray(candidates, dtype=np.int64)
    limit_array = np.ascontiguousarray(limits, dtype=np.int64)
    counts = np.zeros((len(candidate_array), len(limit_array)), dtype=np.int64)
    scanned = _rs.count_from_candidates(
        indptr,
        indices,
        np.ascontiguousarray(is_anchor, dtype=np.bool_).view(np.uint8),
        candidate_array,
        limit_array,
        counts.reshape(-1),
    )
    return CountResult(counts=counts, edges_scanned=scanned)


def weak_components(indptr: IndexArray, indices: IndexArray) -> DistanceArray:
    """Rust counterpart of :func:`numba_engine.weak_components`."""
    if not _usable(indptr, indices):
        return _fallback().weak_components(indptr, indices)
    _check(indptr, indices)
    labels = np.empty(len(indptr) - 1, dtype=np.int64)
    _rs.weak_components(indptr, indices, labels)
    return labels


def make_handle(
    indptr: IndexArray, indices: IndexArray, t_indptr: IndexArray, t_indices: IndexArray
) -> Any | None:
    """Build a validated graph handle for one-call array queries, or None.

    None when the arrays are not contiguous int32, in which case callers use
    the kernels above (and their fallbacks).
    """
    if not _usable(indptr, indices, t_indptr, t_indices):
        return None
    return _rs.Handle(indptr, indices, t_indptr, t_indices)


ENGINE = Engine(
    "rust",
    multi_source_bfs,
    per_candidate_bfs,
    count_from_anchors,
    count_from_candidates,
    weak_components,
)
