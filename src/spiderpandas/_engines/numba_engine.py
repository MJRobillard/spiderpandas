"""Compiled engine: Numba kernels written as plain loops.

Single-threaded by default, so that comparisons against other single-threaded
implementations measure algorithms rather than core counts; the multi-source
search's large layers can use more threads (``compute.threads``). Kernels
compile on first use and are cached on disk afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numba
import numpy as np
import numpy.typing as npt
from numba import njit, prange

from spiderpandas._engines.base import (
    MIN_SWITCH_ENTRIES,
    UNREACHED,
    BoolArray,
    CandidateResult,
    CountResult,
    DistanceArray,
    Engine,
    IndexArray,
    SearchResult,
    Workspace,
    rough_pull_cost,
    source_positions,
)

# Direction-optimizing search (Beamer, Asanovic and Patterson, SC 2012), with
# the switch priced by the early-termination model of docs/theory.md section 2
# rather than a tuned constant. Pushing a layer reads every entry of its
# frontier, m_f. Pulling it makes each unreached node v scan its reverse row of
# r_v entries until one points into the frontier, which an entry does with
# probability about m_f / m, so v reads about min(r_v, m / m_f) entries. At the
# mean row length that sums to U * min(1, n / m_f) over the U entries left,
# plus a pass over the n labels (base.rough_pull_cost), and a layer is pulled
# when that is below m_f. Pricing costs nothing per layer: no pass over the
# unreached nodes. Only layers reading at least MIN_SWITCH_ENTRIES (base) are
# priced, and only once they read 1 / GATE of the entries left.
GATE = 64
# With more than one thread, a pushed layer runs in parallel once its frontier
# reads at least n / PARALLEL_PUSH_RATIO entries.
PARALLEL_PUSH_RATIO = 64
CHUNKS_PER_THREAD = 64

# Slots of the search state the kernels below share with the driver.
HEAD, SIZE, LAYER, SCANNED, TRUNCATED, CONSUMED, FRONTIER_ENTRIES, PUSH_NEXT = range(8)
# What a pushing run hands back to the driver: the search ended, or the next
# layer is large enough to price a pulled or parallel layer.
DONE, CHECK = 0, 1


@njit(cache=True)
def _seed(indptr, sources, distance, order, state):  # type: ignore[no-untyped-def]
    # `distance` holds -1 (base.UNREACHED) everywhere on entry. `order`
    # receives every labeled node in search order: it is the queue, layer by
    # layer, and afterwards the list of entries to reset.
    size = 0
    entries = 0
    for i in range(sources.shape[0]):
        s = sources[i]
        if distance[s] == -1:
            distance[s] = 0
            order[size] = s
            size += 1
            entries += indptr[s + 1] - indptr[s]
    state[SIZE] = size
    state[FRONTIER_ENTRIES] = entries


@njit(cache=True)
def _push(  # type: ignore[no-untyped-def]
    indptr, indices, distance, order, limit, budget, min_switch, gate, parallel_from, state
):
    # Expands layers one node at a time until the search ends, or until a
    # layer is large enough that the driver should price pulling it (gate >
    # 0) or pushing it in parallel (parallel_from >= 0). A negative budget
    # means none; otherwise the search stops inside the layer that crosses
    # it, keeping that layer's labels, which are exact but incomplete.
    head = state[HEAD]
    size = state[SIZE]
    layer = state[LAYER]
    scanned = state[SCANNED]
    consumed = state[CONSUMED]
    entries = state[FRONTIER_ENTRIES]
    may_switch = state[PUSH_NEXT] == 0
    total = indptr[indptr.shape[0] - 1]
    mode = DONE
    truncated = False
    while layer < limit and head < size:
        if budget >= 0 and scanned >= budget:
            truncated = True
            break
        if may_switch and entries >= min_switch:
            if (gate > 0 and entries * gate >= total - consumed) or (
                parallel_from >= 0 and entries >= parallel_from
            ):
                mode = CHECK
                break
        may_switch = True
        layer += 1
        consumed += entries
        end = size
        next_entries = 0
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
                    next_entries += indptr[w + 1] - indptr[w]
            if budget >= 0 and scanned > budget and head < end:
                layer -= 1
                truncated = True
                break
        if truncated:
            break
        entries = next_entries
    state[HEAD] = head
    state[SIZE] = size
    state[LAYER] = layer
    state[SCANNED] = scanned
    state[TRUNCATED] = truncated
    state[CONSUMED] = consumed
    state[FRONTIER_ENTRIES] = entries
    state[PUSH_NEXT] = 0
    return mode


@njit(cache=True)
def _mark(order, head, size, bits):  # type: ignore[no-untyped-def]
    bits[:] = 0
    for i in range(head, size):
        u = order[i]
        bits[u >> 6] |= np.int64(1) << (u & 63)


@njit(parallel=True, cache=True)
def _pull_layer(  # type: ignore[no-untyped-def]
    t_indptr, t_indices, indptr, frontier, bounds, distance, found, layer, n, stats
):
    # Chunk c owns words bounds[c]:bounds[c + 1] of `found` and the nodes they
    # cover, so no two threads write one word or one label. Each chunk also
    # sums the reverse rows of the nodes it leaves unreached.
    for c in prange(bounds.shape[0] - 1):
        added = 0
        entries = 0
        scanned = 0
        left = 0
        for w in range(bounds[c], bounds[c + 1]):
            word = 0
            for b in range(64):
                v = w * 64 + b
                if v >= n:
                    break
                if distance[v] == -1:
                    hit = False
                    for j in range(t_indptr[v], t_indptr[v + 1]):
                        u = t_indices[j]
                        scanned += 1
                        if (frontier[u >> 6] >> (u & 63)) & 1:
                            hit = True
                            break
                    if hit:
                        distance[v] = layer
                        word |= 1 << b
                        added += 1
                        entries += indptr[v + 1] - indptr[v]
                    else:
                        left += t_indptr[v + 1] - t_indptr[v]
            found[w] = word
        stats[c, 0] = added
        stats[c, 1] = entries
        stats[c, 2] = scanned
        stats[c, 3] = left


@njit(parallel=True, cache=True)
def _list_found(found, bounds, added, order):  # type: ignore[no-untyped-def]
    # Writes the set bits of `found` to the front of `order`, in node order;
    # chunk c holds added[c] of them.
    chunks = bounds.shape[0] - 1
    offsets = np.empty(chunks, dtype=np.int64)
    size = 0
    for c in range(chunks):
        offsets[c] = size
        size += added[c]
    for c in prange(chunks):
        p = offsets[c]
        for w in range(bounds[c], bounds[c + 1]):
            x = found[w]
            if x != 0:
                for b in range(64):
                    if (x >> b) & 1:
                        order[p] = w * 64 + b
                        p += 1
    return size


@njit(parallel=True, cache=True)
def _frontier_entries(indptr, order, head, size):  # type: ignore[no-untyped-def]
    counts = np.zeros(size - head + 1, dtype=np.int64)
    for i in prange(size - head):
        u = order[head + i]
        counts[i + 1] = indptr[u + 1] - indptr[u]
    return np.cumsum(counts)


@njit(parallel=True, cache=True)
def _push_layer(indptr, indices, order, bounds, distance, flags, layer):  # type: ignore[no-untyped-def]
    # Two threads may label the same node; both store the same values.
    for c in prange(bounds.shape[0] - 1):
        for i in range(bounds[c], bounds[c + 1]):
            u = order[i]
            for j in range(indptr[u], indptr[u + 1]):
                w = indices[j]
                if distance[w] == -1:
                    distance[w] = layer
                    flags[w] = 1


@njit(parallel=True, cache=True)
def _append_flags(flags, indptr, blocks, order, size, stats):  # type: ignore[no-untyped-def]
    # Appends the flagged nodes to `order` in node order and clears the flags.
    chunks = blocks.shape[0] - 1
    for c in prange(chunks):
        added = 0
        entries = 0
        for v in range(blocks[c], blocks[c + 1]):
            if flags[v]:
                added += 1
                entries += indptr[v + 1] - indptr[v]
        stats[c, 0] = added
        stats[c, 1] = entries
    offsets = np.empty(chunks, dtype=np.int64)
    for c in range(chunks):
        offsets[c] = size
        size += stats[c, 0]
    for c in prange(chunks):
        p = offsets[c]
        for v in range(blocks[c], blocks[c + 1]):
            if flags[v]:
                flags[v] = 0
                order[p] = v
                p += 1
    return size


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


@njit(parallel=True, cache=True)
def _per_candidate_rows(  # type: ignore[no-untyped-def]
    indptr, indices, target, candidates, total, depth, reach_only, stamps, queues, first, chunk
):
    # _per_candidate across rows of scratch: iteration r takes chunks r, r + R,
    # r + 2R, ... of `chunk` candidates with stamps[r] and queues[r], so the
    # result does not depend on how the iterations are scheduled.
    rows = stamps.shape[0]
    count = candidates.shape[0]
    distance = np.full(count, -1, dtype=np.int64)
    chunks = (count + chunk - 1) // chunk
    scanned_by = np.zeros(rows, dtype=np.int64)
    for r in prange(rows):
        stamp = stamps[r]
        queue = queues[r]
        scanned = 0
        for ch in range(r, chunks, rows):
            for c in range(ch * chunk, min(count, (ch + 1) * chunk)):
                v = candidates[c]
                best = target[v] if target[v] >= 0 else total + 1
                search = first + c + 1
                stamp[v] = search
                queue[0] = v
                head = 0
                tail = 1
                layer = 0
                settled = reach_only and best <= total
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
                                    if target[w] == 0 or (reach_only and best <= total):
                                        settled = True
                                        break
                                queue[tail] = w
                                tail += 1
                if best <= total:
                    distance[c] = best
        scanned_by[r] = scanned
    return distance, scanned_by.sum()


@njit(parallel=True, cache=True)
def _count_from_candidates_rows(  # type: ignore[no-untyped-def]
    indptr, indices, is_anchor, candidates, limits, stamps, queues, chunk
):
    # _count_from_candidates across rows of scratch, as _per_candidate_rows.
    rows = stamps.shape[0]
    count = candidates.shape[0]
    n_limits = limits.shape[0]
    deepest = limits[n_limits - 1]
    counts = np.zeros((count, n_limits), dtype=np.int64)
    chunks = (count + chunk - 1) // chunk
    scanned_by = np.zeros(rows, dtype=np.int64)
    for r in prange(rows):
        stamp = stamps[r]
        queue = queues[r]
        scanned = 0
        for ch in range(r, chunks, rows):
            for c in range(ch * chunk, min(count, (ch + 1) * chunk)):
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
                    lo = 0
                    while limits[lo] < layer:
                        lo += 1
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
                                    for j in range(lo, n_limits):
                                        counts[c, j] += 1
                                queue[tail] = w
                                tail += 1
        scanned_by[r] = scanned
    return counts, scanned_by.sum()


def _limit(max_hops: int | None, n: int) -> int:
    return n if max_hops is None else max_hops


def _split(prefix: IndexArray, parts: int) -> npt.NDArray[np.int64]:
    """Cut points dividing a cumulative count into at most `parts` ranges of equal weight."""
    cuts = np.searchsorted(prefix, np.linspace(0, prefix[-1], parts + 1))
    cuts[0], cuts[-1] = 0, len(prefix) - 1
    return np.unique(cuts).astype(np.int64)


@contextmanager
def _threads(count: int) -> Iterator[None]:
    previous = numba.get_num_threads()
    numba.set_num_threads(max(1, min(count, numba.config.NUMBA_NUM_THREADS)))  # type: ignore[attr-defined]
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _pull_wins(state: DistanceArray, n_entries: int, n: int, budget: int, bound: int) -> bool:
    """Whether the next layer should be pulled: cheaper, and unable to cross the budget.

    `bound` caps the entries a pulled layer can read: the reverse rows of the
    unreached nodes, known exactly once a layer has been pulled, else ``m``.
    """
    entries = int(state[FRONTIER_ENTRIES])
    within = budget < 0 or int(state[SCANNED]) + bound <= budget
    unexplored = n_entries - int(state[CONSUMED])
    return within and rough_pull_cost(unexplored, entries, n) < entries


def _pull(
    t_indptr: IndexArray,
    t_indices: IndexArray,
    indptr: IndexArray,
    distance: DistanceArray,
    order: DistanceArray,
    limit: int,
    budget: int,
    state: DistanceArray,
    workspace: Workspace | None,
) -> int:
    """Pull layers while that stays cheaper, then hand back to pushing.

    The frontier is a bitmap; the nodes a pulled layer finds are listed in
    `order` only when pushing takes over. Returns the entries in the reverse
    rows of the nodes still unreached.
    """
    n = len(indptr) - 1
    words = (n + 63) // 64
    if workspace is not None and workspace.bits is not None:
        bits = workspace.bits
    else:
        bits = np.empty((2, words), dtype=np.int64)
        if workspace is not None:
            workspace.bits = bits
    frontier, found = bits[0], bits[1]
    _mark(order, state[HEAD], state[SIZE], frontier)
    # Words split so that each chunk reads about as many reverse entries.
    word_entries = t_indptr[np.minimum(np.arange(words + 1, dtype=np.int64) * 64, n)]
    bounds = _split(word_entries, numba.get_num_threads() * CHUNKS_PER_THREAD)
    stats = np.empty((len(bounds) - 1, 4), dtype=np.int64)
    n_entries = int(indptr[-1])
    while True:
        layer = int(state[LAYER]) + 1
        _pull_layer(t_indptr, t_indices, indptr, frontier, bounds, distance, found, layer, n, stats)
        added, entries, scanned, left = (int(x) for x in stats.sum(axis=0))
        state[LAYER] = layer
        state[SCANNED] += scanned
        state[FRONTIER_ENTRIES] = entries
        state[CONSUMED] = n_entries - left
        frontier, found = found, frontier
        if added == 0 or layer >= limit:
            state[HEAD] = state[SIZE] = 0
            return left
        if not _pull_wins(state, n_entries, n, budget, left):
            break
    state[HEAD] = 0
    state[SIZE] = _list_found(frontier, bounds, stats[:, 0].copy(), order)
    state[PUSH_NEXT] = 1
    return left


def _parallel_push(
    indptr: IndexArray,
    indices: IndexArray,
    distance: DistanceArray,
    order: DistanceArray,
    state: DistanceArray,
    workspace: Workspace | None,
) -> None:
    """Push one layer with every thread, frontier split by entries read."""
    n = len(indptr) - 1
    if workspace is not None and workspace.flags is not None:
        flags = workspace.flags
    else:
        flags = np.zeros(n, dtype=np.uint8)
        if workspace is not None:
            workspace.flags = flags
    parts = numba.get_num_threads() * CHUNKS_PER_THREAD
    head, size = int(state[HEAD]), int(state[SIZE])
    bounds = head + _split(_frontier_entries(indptr, order, head, size), parts)
    layer = int(state[LAYER]) + 1
    _push_layer(indptr, indices, order, bounds, distance, flags, layer)
    blocks = np.unique(np.linspace(0, n, parts + 1).astype(np.int64))
    stats = np.empty((len(blocks) - 1, 2), dtype=np.int64)
    state[SIZE] = _append_flags(flags, indptr, blocks, order, size, stats)
    state[HEAD] = size
    state[LAYER] = layer
    state[SCANNED] += state[FRONTIER_ENTRIES]
    state[CONSUMED] += state[FRONTIER_ENTRIES]
    state[FRONTIER_ENTRIES] = stats[:, 1].sum()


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
    """Compiled counterpart of :func:`numpy_engine.multi_source_bfs`.

    Without `transpose`, it reads exactly the same adjacency entries, so
    `edges_scanned` matches, except under `max_entries`: this engine stops
    inside the layer that crosses the budget, the numpy one at its end, so
    labels beyond `layers` and entry counts may differ. With a `workspace`,
    the search writes into its label array and costs time proportional to
    the nodes it reaches rather than to the graph; see :class:`Workspace`.

    With `transpose`, the reverse adjacency, a large layer is pulled instead
    when that is expected to read fewer entries: each unreached node scans
    its reverse row and stops at its first node in the frontier. Pulled
    layers cost O(n) on top and give the same labels, but `edges_scanned`
    counts the reverse entries they read, and a workspace is then cleared in
    full. A layer is pulled only if it cannot cross `max_entries`.

    With `threads` above 1, pulled layers, and pushed layers whose frontier
    reads at least ``n / PARALLEL_PUSH_RATIO`` entries, run in parallel.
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
    limit = _limit(max_hops, n)
    budget = -1 if max_entries is None else max_entries
    gate = GATE if transpose is not None else 0
    parallel_from = max(MIN_SWITCH_ENTRIES, n // PARALLEL_PUSH_RATIO) if threads > 1 else -1
    n_entries = int(indptr[-1])
    state = np.zeros(8, dtype=np.int64)
    _seed(indptr, source_positions(sources), distance, order, state)
    bound = n_entries  # entries a pulled layer can read at most
    pulled = False
    with _threads(threads):
        while True:
            mode = _push(
                indptr,
                indices,
                distance,
                order,
                limit,
                budget,
                MIN_SWITCH_ENTRIES,
                gate,
                parallel_from,
                state,
            )
            if mode == DONE:
                break
            if transpose is not None and _pull_wins(state, n_entries, n, budget, bound):
                t_indptr, t_indices = transpose
                bound = _pull(
                    t_indptr, t_indices, indptr, distance, order, limit, budget, state, workspace
                )
                pulled = True
                continue
            entries = int(state[FRONTIER_ENTRIES])
            if parallel_from >= 0 and entries >= parallel_from:
                if budget < 0 or int(state[SCANNED]) + entries <= budget:
                    _parallel_push(indptr, indices, distance, order, state, workspace)
                    continue
            state[PUSH_NEXT] = 1  # push this layer one node at a time
    if workspace is not None:
        workspace.labeled = -1 if pulled else int(state[SIZE])
    return SearchResult(
        distance=distance,
        edges_scanned=int(state[SCANNED]),
        layers=int(state[LAYER]),
        truncated=bool(state[TRUNCATED]),
    )


# Candidates per chunk of a parallel per-candidate search, and the scratch
# row's stamps start over below this many ids so that int32 stamps never wrap.
CANDIDATE_CHUNK = 16
_STAMP_LIMIT = np.iinfo(np.int32).max


def _thread_scratch(
    workspace: Workspace, n: int, rows: int, count: int
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], int]:
    """Per-row int32 stamps and queues for `rows` parallel searches, and the first search id."""
    stamps = workspace.thread_stamps
    if (
        stamps is None
        or stamps.shape[0] < rows
        or workspace.thread_searches + count >= _STAMP_LIMIT
    ):
        stamps = np.zeros((rows, n), dtype=np.int32)
        stamps.fill(0)  # commit the pages now, not inside a timed search
        workspace.thread_stamps = stamps
        workspace.thread_queues = np.zeros((rows, n), dtype=np.int32)
        workspace.thread_searches = 0
    queues = workspace.thread_queues
    assert queues is not None
    first = workspace.thread_searches
    workspace.thread_searches += count
    return stamps[:rows], queues[:rows], first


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
    """Compiled counterpart of :func:`numpy_engine.per_candidate_bfs`.

    A search stops the moment it discovers an anchor, mid-layer, which is the
    strongest form of the per-candidate strategy. It therefore reads at most
    as many entries as the numpy version, usually fewer. A `workspace` lends
    its scratch arrays to consecutive calls. With `threads` above 1, the
    candidates are searched in parallel, each thread with scratch arrays of
    its own that the workspace keeps: about 8n bytes per thread.
    """
    total = _limit(max_hops, len(target))
    depth = total if forward_hops is None else forward_hops
    candidate_array: npt.NDArray[np.int64] = np.ascontiguousarray(candidates, dtype=np.int64)
    target_array = np.ascontiguousarray(target, dtype=np.int64)
    n = len(target)
    if workspace is None:
        workspace = Workspace(n)
    if threads > 1 and len(candidate_array) > CANDIDATE_CHUNK:
        with _threads(threads):
            rows = numba.get_num_threads()
            stamps, queues, first = _thread_scratch(workspace, n, rows, len(candidate_array))
            distance, scanned = _per_candidate_rows(
                indptr,
                indices,
                target_array,
                candidate_array,
                total,
                depth,
                reach_only,
                stamps,
                queues,
                first,
                CANDIDATE_CHUNK,
            )
        return CandidateResult(distance=distance, edges_scanned=int(scanned))
    if workspace.stamp is None or workspace.queue is None:
        workspace.stamp = np.zeros(n, dtype=np.int64)
        workspace.queue = np.empty(n, dtype=np.int64)
    first = workspace.searches
    workspace.searches += len(candidate_array)
    distance, scanned = _per_candidate(
        indptr,
        indices,
        target_array,
        candidate_array,
        total,
        depth,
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
    threads: int = 1,
) -> CountResult:
    """Compiled counterpart of :func:`numpy_engine.count_from_candidates`.

    With `threads` above 1, the candidates are counted in parallel, with
    int32 scratch arrays of about 8n bytes per thread allocated per call.
    """
    candidate_array = np.ascontiguousarray(candidates, dtype=np.int64)
    limit_array = np.ascontiguousarray(limits, dtype=np.int64)
    if threads > 1 and len(candidate_array) > CANDIDATE_CHUNK:
        n = len(is_anchor)
        with _threads(threads):
            rows = numba.get_num_threads()
            stamps = np.zeros((rows, n), dtype=np.int32)
            queues = np.zeros((rows, n), dtype=np.int32)
            counts, scanned = _count_from_candidates_rows(
                indptr,
                indices,
                np.ascontiguousarray(is_anchor),
                candidate_array,
                limit_array,
                stamps,
                queues,
                CANDIDATE_CHUNK,
            )
        return CountResult(counts=counts, edges_scanned=int(scanned))
    counts, scanned = _count_from_candidates(
        indptr, indices, np.ascontiguousarray(is_anchor), candidate_array, limit_array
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
