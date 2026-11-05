"""Reference engine: vectorized numpy kernels.

Always available. Work is batched per frontier, so interpreter overhead is paid
once per hop for the multi-source search, but once per candidate per hop for
the per-candidate search.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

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
    sources: IndexArray | BoolArray,
    max_hops: int | None = None,
    workspace: Workspace | None = None,
    max_entries: int | None = None,
    transpose: tuple[IndexArray, IndexArray] | None = None,
    threads: int = 1,
) -> SearchResult:
    """Search outward from every source at once.

    Each node enters the frontier at most once, so each adjacency entry is
    read at most once and the total work is bounded by the number of edges.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSR structure; row ``v`` lists the nodes one hop from ``v``.
    sources : numpy.ndarray of bool or int
        Positional mask of the start nodes, which are at distance 0, or
        their positions.
    max_hops : int, optional
        Stop after this many layers. ``None`` searches until the frontier
        empties.
    workspace : Workspace, optional
        Ignored; this engine allocates its result.
    max_entries : int, optional
        Budget of adjacency entries. The search stops once it has read this
        many, at the end of a layer here (the compiled engine stops inside
        it), and reports itself truncated if nodes remained to expand. Every
        label is exact; nodes beyond `layers` hops may be unlabeled.
    transpose : tuple of numpy.ndarray, optional
        Ignored; this engine always expands the frontier.
    threads : int, default 1
        Ignored; this engine is single-threaded.

    Returns
    -------
    SearchResult
    """
    n = len(indptr) - 1
    distance = np.full(n, UNREACHED, dtype=np.int64)
    frontier = np.unique(source_positions(sources))
    distance[frontier] = 0
    limit = n if max_hops is None else max_hops
    edges_scanned = 0
    layer = 0
    dense_above = max(1, n // DENSE_FRONTIER_RATIO)
    truncated = False
    while layer < limit and len(frontier):
        if max_entries is not None and edges_scanned >= max_entries:
            truncated = True
            break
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
    return SearchResult(
        distance=distance, edges_scanned=edges_scanned, layers=layer, truncated=truncated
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
    workspace : Workspace, optional
        Ignored; this engine needs no scratch space between searches.
    threads : int, default 1
        Ignored; this engine is single-threaded.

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
        # Labels deeper than a split's depth may be present; only one within
        # the limit settles a reach query.
        settled = reach_only and best <= total
        while not settled and layer < depth and layer + 1 < best and len(frontier):
            reached = neighbors(indptr, indices, frontier)
            edges_scanned += len(reached)
            layer += 1
            frontier = np.setdiff1d(np.unique(reached), seen, assume_unique=True)
            known = target[frontier]
            known = known[known != UNREACHED]
            if len(known):
                best = min(best, layer + int(known.min()))
                if reach_only and best <= total:
                    break
            seen = np.union1d(seen, frontier)
        if best <= total:
            distance[i] = best
    return CandidateResult(distance=distance, edges_scanned=edges_scanned)


def _ball_layers(
    indptr: IndexArray, indices: IndexArray, start: int, max_hops: int
) -> tuple[list[npt.NDArray[np.integer]], int]:
    """Layers 0..max_hops of one breadth-first search, and the entries it read."""
    seen: npt.NDArray[np.integer] = np.array([start])
    layers = [seen]
    scanned = 0
    for _ in range(max_hops):
        reached = neighbors(indptr, indices, layers[-1])
        scanned += len(reached)
        fresh = np.setdiff1d(np.unique(reached), seen, assume_unique=True)
        if not len(fresh):
            break
        layers.append(fresh)
        seen = np.union1d(seen, fresh)
    return layers, scanned


def count_from_anchors(
    indptr: IndexArray,
    indices: IndexArray,
    anchors: IndexArray,
    limits: IndexArray,
    n_nodes: int,
) -> CountResult:
    """Count, for every node, the anchors within each hop limit.

    One search per anchor over the backward adjacency, so the cost grows with
    the number of anchors, not the number of nodes.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        Backward CSR structure: row ``v`` lists the nodes one hop *before*
        ``v`` on a path toward the anchors.
    anchors : numpy.ndarray of int
        Anchor positions.
    limits : numpy.ndarray of int
        Hop limits, sorted ascending.
    n_nodes : int
        Number of nodes.

    Returns
    -------
    CountResult
        One row per node.
    """
    counts = np.zeros((n_nodes, len(limits)), dtype=np.int64)
    scanned = 0
    for s in np.asarray(anchors):
        layers, read = _ball_layers(indptr, indices, int(s), int(limits[-1]))
        scanned += read
        for depth, layer in enumerate(layers):
            counts[np.ix_(layer, np.flatnonzero(limits >= depth))] += 1
    return CountResult(counts=counts, edges_scanned=scanned)


def count_from_candidates(
    indptr: IndexArray,
    indices: IndexArray,
    is_anchor: BoolArray,
    candidates: IndexArray,
    limits: IndexArray,
    threads: int = 1,
) -> CountResult:
    """Count the anchors within each hop limit of each candidate.

    One search per candidate over the forward adjacency.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        Forward CSR structure: row ``v`` lists the nodes one hop from ``v``.
    is_anchor : numpy.ndarray of bool
        Positional mask of the anchors.
    candidates : numpy.ndarray of int
        Positions to count for.
    limits : numpy.ndarray of int
        Hop limits, sorted ascending.
    threads : int, default 1
        Ignored; this engine is single-threaded.

    Returns
    -------
    CountResult
        One row per candidate.
    """
    counts = np.zeros((len(candidates), len(limits)), dtype=np.int64)
    scanned = 0
    for row, v in enumerate(np.asarray(candidates)):
        layers, read = _ball_layers(indptr, indices, int(v), int(limits[-1]))
        scanned += read
        per_layer = np.array([is_anchor[layer].sum() for layer in layers])
        depths = np.arange(len(layers))
        counts[row] = [per_layer[depths <= limit].sum() for limit in limits]
    return CountResult(counts=counts, edges_scanned=scanned)


def weak_components(indptr: IndexArray, indices: IndexArray) -> DistanceArray:
    """Weakly connected component of every node, numbered from 0.

    Parameters
    ----------
    indptr, indices : numpy.ndarray
        CSR structure of the directed adjacency.

    Returns
    -------
    numpy.ndarray of int64
    """
    n = len(indptr) - 1
    adjacency = sp.csr_array((np.ones(len(indices), dtype=np.int8), indices, indptr), shape=(n, n))
    _, labels = connected_components(adjacency, directed=True, connection="weak")
    return labels.astype(np.int64)


ENGINE = Engine(
    "numpy",
    multi_source_bfs,
    per_candidate_bfs,
    count_from_anchors,
    count_from_candidates,
    weak_components,
)
