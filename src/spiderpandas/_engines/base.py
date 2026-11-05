"""Types shared by every search engine.

An engine implements the same two kernels over CSR adjacency. Kernels take and
return positional numpy arrays; the id-indexed API lives on
:class:`spiderpandas.Graph`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

UNREACHED = -1

# The compiled engine's search from the anchors prices pulling a layer once
# the layer reads at least MIN_SWITCH_ENTRIES entries, counting the check of
# one node's label as PULL_SCAN_COST entries; the planner models the same rule.
MIN_SWITCH_ENTRIES = 1 << 16
PULL_SCAN_COST = 0.125


def rough_pull_cost(unexplored: float, frontier_entries: float, n_nodes: float) -> float:
    """Entries a pulled layer reads if every unreached node had the mean row length.

    Each unreached node reads about min(r_v, m / F) entries of its reverse
    row for a frontier reading F entries, which at the mean row length sums
    to U * min(1, n / F) over U unexplored entries; checking every label adds
    PULL_SCAN_COST * n. Skewed row lengths only lower the true sum, since
    min(r, m / F) is concave in r.
    """
    return unexplored * min(1.0, n_nodes / max(frontier_entries, 1.0)) + PULL_SCAN_COST * n_nodes


IndexArray = npt.NDArray[np.integer]
BoolArray = npt.NDArray[np.bool_]
DistanceArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class SearchResult:
    """Hop distances from a multi-source search, plus the work it did.

    Attributes
    ----------
    distance : numpy.ndarray of int64
        Hops from the nearest source, or ``UNREACHED``.
    edges_scanned : int
        Adjacency entries read; the quantity ``W`` in ``docs/theory.md``.
    layers : int
        Number of frontiers expanded completely. Every node within this many
        hops of a source is labeled with its exact distance.
    truncated : bool
        Whether a budget stopped the search before its hop limit while the
        frontier was not empty; nodes farther than `layers` hops are then
        unlabeled.
    """

    distance: npt.NDArray[np.int64]
    edges_scanned: int
    layers: int
    truncated: bool = False


@dataclass(frozen=True)
class CandidateResult:
    """Hop distances from separate searches, one per candidate.

    Attributes
    ----------
    distance : numpy.ndarray of int64
        For each candidate, hops to the nearest anchor, or ``UNREACHED``.
    edges_scanned : int
        Adjacency entries read across all searches.
    """

    distance: npt.NDArray[np.int64]
    edges_scanned: int


@dataclass(frozen=True)
class CountResult:
    """Counts of anchors within each of several hop limits.

    Attributes
    ----------
    counts : numpy.ndarray of int64, shape (rows, len(limits))
        ``counts[r, j]`` is the number of distinct anchors within
        ``limits[j]`` hops of row ``r``.
    edges_scanned : int
        Adjacency entries read across all searches.
    """

    counts: npt.NDArray[np.int64]
    edges_scanned: int


class Workspace:
    """Scratch arrays that consecutive searches on one graph share.

    Compiled searches need O(n) scratch space: a label array and a queue for
    the multi-source search, a visit stamp and a queue for per-candidate
    searches. Allocating and clearing them on every call costs more than a
    search that reaches only a few nodes, so callers that search often pass
    one workspace to every call. Engines that need no scratch space ignore
    it.

    The distance array a multi-source search returns with a workspace is the
    workspace's own label array. It stays valid until the next multi-source
    search with the same workspace or :meth:`reset_labels`, which clears only
    the entries the search set, or every entry after a search that pulled
    layers and so labeled most of the graph.

    Parameters
    ----------
    n_nodes : int
        Nodes in the searched graph.
    """

    def __init__(self, n_nodes: int) -> None:
        self.n_nodes = n_nodes
        self.stamp: DistanceArray | None = None
        self.queue: DistanceArray | None = None
        self.searches = 0
        self.labels: DistanceArray | None = None
        self.order: DistanceArray | None = None
        self.labeled = 0
        # Frontier bitmaps and node flags of pulled and parallel layers.
        self.bits: DistanceArray | None = None
        self.flags: npt.NDArray[np.uint8] | None = None
        # Per-thread visit stamps and queues of parallel per-candidate searches.
        self.thread_stamps: npt.NDArray[np.int32] | None = None
        self.thread_queues: npt.NDArray[np.int32] | None = None
        self.thread_searches = 0

    def reset_labels(self) -> None:
        """Return every label set by the last multi-source search to ``UNREACHED``.

        ``labeled`` is the number of labels to clear, listed first in
        ``order``, or -1 to clear them all.
        """
        if self.labels is not None and self.labeled < 0:
            self.labels.fill(UNREACHED)
        elif self.labels is not None and self.order is not None and self.labeled:
            self.labels[self.order[: self.labeled]] = UNREACHED
        self.labeled = 0


def source_positions(sources: IndexArray | BoolArray) -> npt.NDArray[np.int64]:
    """Positions of the start nodes, given as a boolean mask or as positions."""
    array = np.asarray(sources)
    if array.dtype == np.bool_:
        return np.flatnonzero(array).astype(np.int64)
    return np.ascontiguousarray(array, dtype=np.int64)


class MultiSourceKernel(Protocol):
    def __call__(
        self,
        indptr: IndexArray,
        indices: IndexArray,
        sources: IndexArray | BoolArray,
        max_hops: int | None = ...,
        workspace: Workspace | None = ...,
        max_entries: int | None = ...,
        transpose: tuple[IndexArray, IndexArray] | None = ...,
        threads: int = ...,
    ) -> SearchResult: ...


class PerCandidateKernel(Protocol):
    def __call__(
        self,
        indptr: IndexArray,
        indices: IndexArray,
        target: DistanceArray,
        candidates: IndexArray,
        max_hops: int | None = ...,
        forward_hops: int | None = ...,
        reach_only: bool = ...,
        workspace: Workspace | None = ...,
        threads: int = ...,
    ) -> CandidateResult: ...


SourceCountKernel = Callable[[IndexArray, IndexArray, IndexArray, IndexArray, int], CountResult]


class CandidateCountKernel(Protocol):
    def __call__(
        self,
        indptr: IndexArray,
        indices: IndexArray,
        is_anchor: BoolArray,
        candidates: IndexArray,
        limits: IndexArray,
        threads: int = ...,
    ) -> CountResult: ...


ComponentKernel = Callable[[IndexArray, IndexArray], DistanceArray]


@dataclass(frozen=True)
class Engine:
    """A named implementation of the search kernels.

    Attributes
    ----------
    name : str
        Engine name, as accepted by the ``compute.engine`` option.
    multi_source_bfs : callable
        ``(indptr, indices, sources, max_hops, workspace, max_entries,
        transpose, threads) -> SearchResult``. One search from every source
        at once; each adjacency entry is read at most once. `sources` is a
        positional boolean mask or an array of positions. With `max_entries`,
        a layer is kept only if the entries read by the end of it stay within
        that budget; the search stops at the first layer that would exceed
        it. `transpose`, the reverse adjacency, lets an engine pull large
        layers from the unreached nodes; `threads` caps the threads it may
        use. Engines may ignore both.
    per_candidate_bfs : callable
        ``(indptr, indices, target, candidates, max_hops, forward_hops,
        reach_only, workspace, threads) -> CandidateResult``. One search per
        candidate toward nodes with known distances to the anchors, each
        stopping once it cannot improve, or at the first labeled node when
        `reach_only`. `threads` caps the threads it may use; engines may
        ignore it.
    count_from_anchors : callable
        ``(indptr, indices, anchors, limits, n_nodes) -> CountResult``. One
        search per anchor over the backward adjacency; row ``v`` of the result
        counts the anchors whose search reached ``v``.
    count_from_candidates : callable
        ``(indptr, indices, is_anchor, candidates, limits, threads) ->
        CountResult``. One search per candidate over the forward adjacency,
        counting the anchors it reaches. `threads` as for
        `per_candidate_bfs`.
    weak_components : callable
        ``(indptr, indices) -> labels``. Weakly connected component of every
        node, numbered from 0.
    """

    name: str
    multi_source_bfs: MultiSourceKernel
    per_candidate_bfs: PerCandidateKernel
    count_from_anchors: SourceCountKernel
    count_from_candidates: CandidateCountKernel
    weak_components: ComponentKernel
