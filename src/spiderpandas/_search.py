"""Breadth-first search kernels over CSR adjacency.

Internal module: inputs and outputs are positional numpy arrays. The public,
id-indexed API lives on :class:`spiderpandas.Graph`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

UNREACHED = -1

# A frontier is deduplicated by sorting while it holds fewer than n / RATIO
# candidates, and by one linear scan of the distance array once it holds more.
DENSE_FRONTIER_RATIO = 32

IndexArray = npt.NDArray[np.integer]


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
    sources: npt.NDArray[np.bool_],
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
