"""Types shared by every search engine.

An engine implements the same two kernels over CSR adjacency. Kernels take and
return positional numpy arrays; the id-indexed API lives on
:class:`spiderpandas.Graph`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

UNREACHED = -1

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
        Number of frontiers expanded.
    """

    distance: npt.NDArray[np.int64]
    edges_scanned: int
    layers: int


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


MultiSourceKernel = Callable[[IndexArray, IndexArray, BoolArray, "int | None"], SearchResult]
PerCandidateKernel = Callable[
    [IndexArray, IndexArray, DistanceArray, IndexArray, "int | None", "int | None", bool],
    CandidateResult,
]
SourceCountKernel = Callable[[IndexArray, IndexArray, IndexArray, IndexArray, int], CountResult]
CandidateCountKernel = Callable[
    [IndexArray, IndexArray, BoolArray, IndexArray, IndexArray], CountResult
]


@dataclass(frozen=True)
class Engine:
    """A named implementation of the search kernels.

    Attributes
    ----------
    name : str
        Engine name, as accepted by the ``compute.engine`` option.
    multi_source_bfs : callable
        ``(indptr, indices, sources, max_hops) -> SearchResult``. One search
        from every source at once; each adjacency entry is read at most once.
    per_candidate_bfs : callable
        ``(indptr, indices, target, candidates, max_hops, forward_hops,
        reach_only) -> CandidateResult``. One search per candidate toward
        nodes with known distances to the anchors, each stopping once it
        cannot improve, or at the first labeled node when `reach_only`.
    count_from_anchors : callable
        ``(indptr, indices, anchors, limits, n_nodes) -> CountResult``. One
        search per anchor over the backward adjacency; row ``v`` of the result
        counts the anchors whose search reached ``v``.
    count_from_candidates : callable
        ``(indptr, indices, is_anchor, candidates, limits) -> CountResult``.
        One search per candidate over the forward adjacency, counting the
        anchors it reaches.
    """

    name: str
    multi_source_bfs: MultiSourceKernel
    per_candidate_bfs: PerCandidateKernel
    count_from_anchors: SourceCountKernel
    count_from_candidates: CandidateCountKernel
