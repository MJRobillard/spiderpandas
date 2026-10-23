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


@njit(cache=True)
def _multi_source(indptr, indices, sources, limit, distance, order, budget):  # type: ignore[no-untyped-def]  # noqa: E501
    # `distance` holds -1 (base.UNREACHED) everywhere on entry. `order`
    # receives every labeled node in search order: it is the queue, layer by
    # layer, and afterwards the list of entries to reset. A negative budget
    # means none; otherwise the search stops inside the layer that crosses
    # it, keeping that layer's labels, which are exact but incomplete.
    size = 0
    for i in range(sources.shape[0]):
        s = sources[i]
        if distance[s] == -1:
            distance[s] = 0
            order[size] = s
            size += 1
    scanned = 0
    layer = 0
    head = 0
    truncated = False
    while layer < limit and head < size:
        if budget >= 0 and scanned >= budget:
            truncated = True
            break
        layer += 1
        end = size
        while head < end:
            u = order[head]
            head += 1
            for j in range(indptr[u], indptr[u + 1]):
                w = indices[j]
                scanned += 1
                if distance[w] == -1:
                    distance[w] = layer
                    order[size] = w
                    size += 1
            if budget >= 0 and scanned > budget and head < end:
                layer -= 1
                truncated = True
                break
        if truncated:
            break
    return scanned, layer, size, truncated


@njit(cache=True)
def _per_candidate(  # type: ignore[no-untyped-def]
    indptr, indices, target, candidates, total, depth, reach_only, stamp, queue, first
):
    # stamp[v] == search id marks v as visited by the current search, so no
    # O(n) reset is needed between searches. Ids continue from `first`, so
    # one stamp array serves consecutive calls.
    distance = np.full(candidates.shape[0], -1, dtype=np.int64)
    scanned = 0
    for c in range(candidates.shape[0]):
        v = candidates[c]
        best = target[v] if target[v] >= 0 else total + 1
        search = first + c + 1
        stamp[v] = search
        queue[0] = v
        head = 0
        tail = 1
        layer = 0
        # A reach query is settled by any label within the limit, the
        # candidate's own included. Labels deeper than a split's depth may be
        # present, so a label beyond the limit settles nothing.
        settled = reach_only and best <= total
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
                            if target[w] == 0 or (reach_only and best <= total):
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
    sources: IndexArray | BoolArray,
    max_hops: int | None = None,
    workspace: Workspace | None = None,
    max_entries: int | None = None,
) -> SearchResult:
    """Compiled counterpart of :func:`numpy_engine.multi_source_bfs`.

    Reads exactly the same adjacency entries, so `edges_scanned` matches,
    except under `max_entries`: this engine stops inside the layer that
    crosses the budget, the numpy one at its end, so labels beyond `layers`
    and entry counts may differ. With a `workspace`, the search
    writes into its label array and costs time proportional to the nodes it
    reaches rather than to the graph; see :class:`Workspace`.
    """
    n = len(indptr) - 1
    if workspace is None:
        distance = np.full(n, UNREACHED, dtype=np.int64)
        order = np.empty(n, dtype=np.int64)
    else:
        workspace.reset_labels()
        if workspace.labels is None or workspace.order is None:
            workspace.labels = np.full(n, UNREACHED, dtype=np.int64)
            workspace.order = np.empty(n, dtype=np.int64)
        distance, order = workspace.labels, workspace.order
    scanned, layers, labeled, truncated = _multi_source(
        indptr,
        indices,
        source_positions(sources),
        _limit(max_hops, n),
        distance,
        order,
        -1 if max_entries is None else max_entries,
    )
    if workspace is not None:
        workspace.labeled = int(labeled)
    return SearchResult(
        distance=distance,
        edges_scanned=int(scanned),
        layers=int(layers),
        truncated=bool(truncated),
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
) -> CandidateResult:
    """Compiled counterpart of :func:`numpy_engine.per_candidate_bfs`.

    A search stops the moment it discovers an anchor, mid-layer, which is the
    strongest form of the per-candidate strategy. It therefore reads at most
    as many entries as the numpy version, usually fewer. A `workspace` lends
    its scratch arrays to consecutive calls.
    """
    total = _limit(max_hops, len(target))
    candidate_array: npt.NDArray[np.int64] = np.ascontiguousarray(candidates, dtype=np.int64)
    n = len(target)
    if workspace is None:
        workspace = Workspace(n)
    if workspace.stamp is None or workspace.queue is None:
        workspace.stamp = np.zeros(n, dtype=np.int64)
        workspace.queue = np.empty(n, dtype=np.int64)
    first = workspace.searches
    workspace.searches += len(candidate_array)
    distance, scanned = _per_candidate(
        indptr,
        indices,
        np.ascontiguousarray(target, dtype=np.int64),
        candidate_array,
        total,
        total if forward_hops is None else forward_hops,
        reach_only,
        workspace.stamp,
        workspace.queue,
        first,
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


@njit(cache=True)
def _find(parent, v):  # type: ignore[no-untyped-def]
    while parent[v] != v:
        parent[v] = parent[parent[v]]
        v = parent[v]
    return v


@njit(cache=True)
def _weak_components(indptr, indices):  # type: ignore[no-untyped-def]
    # Union-find over the edges. Each set's root is its smallest node, so
    # numbering roots in node order labels every node after its root.
    n = indptr.shape[0] - 1
    parent = np.arange(n)
    for v in range(n):
        for j in range(indptr[v], indptr[v + 1]):
            a = _find(parent, v)
            b = _find(parent, indices[j])
            if a < b:
                parent[b] = a
            elif b < a:
                parent[a] = b
    labels = np.empty(n, dtype=np.int64)
    count = 0
    for v in range(n):
        root = _find(parent, v)
        if root == v:
            labels[v] = count
            count += 1
        else:
            labels[v] = labels[root]
    return labels


def weak_components(indptr: IndexArray, indices: IndexArray) -> DistanceArray:
    """Compiled counterpart of :func:`numpy_engine.weak_components`."""
    labels: DistanceArray = _weak_components(
        np.ascontiguousarray(indptr, dtype=np.int64), np.ascontiguousarray(indices, dtype=np.int64)
    )
    return labels


ENGINE = Engine(
    "numba",
    multi_source_bfs,
    per_candidate_bfs,
    count_from_anchors,
    count_from_candidates,
    weak_components,
)
