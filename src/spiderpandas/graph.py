"""The :class:`Graph` container."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

from spiderpandas import _sequential
from spiderpandas._config import get_option
from spiderpandas._engines import UNREACHED, Engine, SearchResult, Workspace, get_engine
from spiderpandas._planner import (
    AnchorSearch,
    Option,
    QueryPlan,
    Replan,
    _growth,
    anchor_search_budget,
    forward_threads,
    plan_query,
)
from spiderpandas.classes import ClassSpec
from spiderpandas.stats import GraphStats, compute_stats

if TYPE_CHECKING:
    from spiderpandas.prepared import PreparedAnchors

__all__ = ["Graph"]


Direction = Literal["out", "in"]
SearchDirection = Literal["out", "in", "both"]
Selection = ClassSpec | str | pd.Series | npt.ArrayLike

_MAX_REPORTED = 5
# Share of the chosen plan's estimated time that the search from the anchors
# may take before the plan runs; see QueryPlan.anchor_search.
ANCHOR_SEARCH_BUDGET = 1.0
# The search direction that runs the same walks from the other end.
_REVERSED: dict[str, SearchDirection] = {"out": "in", "in": "out", "both": "both"}


def _compact(matrix: sp.csr_array) -> sp.csr_array:
    """Store the same adjacency in the smallest types that hold it.

    Positions and offsets fit in int32 below 2**31 nodes and entries, which
    halves the arrays every search reads. The values are edge multiplicities,
    which only :meth:`Graph.count_walks` uses; they are almost always 1 and
    are kept in the smallest unsigned type that holds the largest.
    """
    index = np.int32 if max(matrix.shape[0], matrix.nnz) < 2**31 else np.int64
    value = np.min_scalar_type(int(matrix.data.max(initial=1)))
    compact = sp.csr_array(
        (matrix.data.astype(value), matrix.indices.astype(index), matrix.indptr.astype(index)),
        shape=matrix.shape,
    )
    compact.has_canonical_format = True
    return compact


class Graph:
    """A directed graph with node attributes held in pandas.

    Nodes keep their original ids for everything a user sees; internally they
    are numbered ``0..n-1`` in node-table order, and adjacency is stored twice
    as compressed sparse rows (out-neighbors and in-neighbors) so that a search
    can run in either direction at the same cost.

    Construct graphs with :meth:`Graph.from_pandas`. A graph is immutable.

    Attributes
    ----------
    nodes : DataFrame
        Node attributes, indexed by node id.
    ids : Index
        Node ids in internal order; ``ids[i]`` is the node with internal id ``i``.
    out_csr : scipy.sparse.csr_array
        Adjacency matrix A with ``A[u, v]`` the number of edges ``u -> v``.
        Row ``u`` lists the out-neighbors of ``u``.
    in_csr : scipy.sparse.csr_array
        The transpose of `out_csr`; row ``v`` lists the in-neighbors of ``v``.

    See Also
    --------
    Graph.from_pandas : Build a graph from edge and node tables.
    """

    def __init__(
        self,
        nodes: pd.DataFrame,
        out_csr: sp.csr_array,
        *,
        n_edges: int,
        max_categories: int = 64,
    ) -> None:
        self.nodes = nodes
        self.ids: pd.Index = nodes.index
        self.out_csr = out_csr
        self.in_csr: sp.csr_array = out_csr.T.tocsr()
        self.n_edges = n_edges
        self._max_categories = max_categories

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    def from_pandas(
        cls,
        edges: pd.DataFrame,
        nodes: pd.DataFrame | None = None,
        *,
        src: str = "src",
        dst: str = "dst",
        id: str = "id",
        max_categories: int = 64,
        compute_stats: bool = True,
    ) -> Graph:
        """Build a graph from an edge table and an optional node table.

        Parameters
        ----------
        edges : DataFrame
            One row per directed edge. Repeated rows are parallel edges and
            are kept, as are self-loops. Columns other than `src` and `dst`
            are ignored.
        nodes : DataFrame, optional
            One row per node: an `id` column plus any attribute columns. Row
            order fixes the internal numbering. When omitted, nodes are taken
            from the edge endpoints in order of first appearance and carry no
            attributes.
        src, dst : str, default "src", "dst"
            Edge source and destination columns.
        id : str, default "id"
            Node id column of `nodes`.
        max_categories : int, default 64
            Attribute columns with at most this many distinct values are
            profiled into :attr:`stats`.
        compute_stats : bool, default True
            Compute :attr:`stats` now rather than on first access.

        Returns
        -------
        Graph

        Raises
        ------
        ValueError
            If any id is missing, a node id is repeated, or an edge refers to
            a node absent from `nodes`.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm", "Dewey"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey", "Jamie"]})
        >>> nodes = pd.DataFrame({"id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"],
        ...                       "in_trouble": [True, True, False, False, False]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> g
        <spiderpandas.Graph: 5 nodes, 4 edges, 1 attribute column>
        >>> g.degree("in")
        id
        Francis    0
        Reese      1
        Malcolm    1
        Dewey      1
        Jamie      1
        Name: in_degree, dtype: int64
        """
        for col in (src, dst):
            if col not in edges.columns:
                raise KeyError(f"edge column {col!r} not found")
            _require_no_nulls(edges[col], f"edge column {col!r}")

        if nodes is None:
            endpoints = pd.concat([edges[src], edges[dst]], ignore_index=True)
            codes, uniques = pd.factorize(endpoints)
            index = pd.Index(uniques, name=id)
            node_table = pd.DataFrame(index=index)
            s, d = codes[: len(edges)], codes[len(edges) :]
        else:
            if id not in nodes.columns:
                raise KeyError(f"node id column {id!r} not found")
            _require_no_nulls(nodes[id], f"node column {id!r}")
            dupes = nodes[id][nodes[id].duplicated()]
            if len(dupes):
                raise ValueError(f"duplicate node ids: {_preview(dupes)}")
            node_table = nodes.set_index(id)
            s, d = _locate(node_table.index, edges[src], edges[dst])

        n = len(node_table)
        weights = np.ones(len(s), dtype=np.int64)
        out_csr = sp.csr_array((weights, (s, d)), shape=(n, n))
        out_csr.sum_duplicates()
        out_csr.sort_indices()
        out_csr = _compact(out_csr)

        graph = cls(node_table, out_csr, n_edges=len(edges), max_categories=max_categories)
        if compute_stats:
            _ = graph.stats
        return graph

    # ------------------------------------------------------------------
    # Size and structure

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.ids)

    def degree(self, direction: Direction = "out") -> pd.Series:
        """Return the number of distinct neighbors of every node.

        Parameters
        ----------
        direction : {"out", "in"}, default "out"
            Count out-neighbors or in-neighbors.

        Returns
        -------
        Series
            Indexed by node id, named ``"out_degree"`` or ``"in_degree"``.
        """
        return pd.Series(self._degree(direction), index=self.ids, name=f"{direction}_degree")

    def _degree(self, direction: Direction) -> npt.NDArray[np.int64]:
        if direction == "out":
            return self._out_degree
        if direction == "in":
            return self._in_degree
        raise ValueError(f"direction must be 'out' or 'in', got {direction!r}")

    @cached_property
    def _out_degree(self) -> npt.NDArray[np.int64]:
        return np.diff(self.out_csr.indptr).astype(np.int64)

    @cached_property
    def _in_degree(self) -> npt.NDArray[np.int64]:
        return np.diff(self.in_csr.indptr).astype(np.int64)

    @cached_property
    def _undirected_degree(self) -> npt.NDArray[np.int64]:
        return np.diff(self._undirected_csr.indptr).astype(np.int64)

    def _search_degrees(
        self, direction: SearchDirection
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Degrees in the adjacency searched from the anchors, and from the candidates."""
        if direction == "out":
            return self._in_degree, self._out_degree
        if direction == "in":
            return self._out_degree, self._in_degree
        return self._undirected_degree, self._undirected_degree

    # ------------------------------------------------------------------
    # Ids

    def to_internal(self, ids: Hashable | npt.ArrayLike) -> npt.NDArray[np.intp]:
        """Translate node ids to internal positions ``0..n-1``.

        Parameters
        ----------
        ids : scalar or array-like
            Node ids.

        Returns
        -------
        numpy.ndarray of int

        Raises
        ------
        KeyError
            If any id is not a node of the graph.
        """
        values = pd.Index(np.atleast_1d(np.asarray(ids, dtype=object)))
        positions = self.ids.get_indexer(values)
        unknown = values[positions < 0]
        if len(unknown):
            raise KeyError(f"unknown node ids: {_preview(unknown)}")
        return positions

    def to_external(self, positions: npt.ArrayLike) -> pd.Index:
        """Translate internal positions back to node ids.

        Parameters
        ----------
        positions : array-like of int

        Returns
        -------
        Index
        """
        return self.ids.take(np.asarray(positions, dtype=np.intp))

    # ------------------------------------------------------------------
    # Selections

    def members(self, selection: Selection) -> pd.Index:
        """Return the ids of the selected nodes.

        Parameters
        ----------
        selection : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to select. A string is evaluated against :attr:`nodes`
            with :meth:`pandas.DataFrame.eval`, so ``"is_fraud"`` and
            ``"risk == 'high' and age > 30"`` both work. An Index holds node
            ids, such as one this method returned; hop queries look them up
            without a pass over the graph, so on large graphs it is the
            fastest way to name a few nodes. A boolean Series must be indexed
            by node id; an array is taken positionally, in :attr:`ids` order.
            Missing values never select a node.

        Returns
        -------
        Index

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> nodes = pd.DataFrame({"id": ["Lois", "Hal", "Francis", "Reese"],
        ...                       "in_trouble": [False, True, True, True],
        ...                       "age": [40, 42, 19, 15]})
        >>> edges = pd.DataFrame({"src": ["Lois"], "dst": ["Hal"]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> list(g.members("in_trouble and age < 21"))
        ['Francis', 'Reese']
        >>> list(g.members(spd.cls(in_trouble=True)))
        ['Hal', 'Francis', 'Reese']
        """
        return self.ids[self._mask(selection)]

    def volume(self, selection: Selection, direction: Direction = "in") -> int:
        """Return the summed degree of the selected nodes.

        The volume of a frontier is the exact number of adjacency entries a
        search scans when it expands that frontier by one hop.

        Parameters
        ----------
        selection : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to sum over; see :meth:`members`.
        direction : {"in", "out"}, default "in"
            Sum in-degrees (a backward hop) or out-degrees (a forward hop).

        Returns
        -------
        int
        """
        mask = self._mask(selection)
        return int(self._degree(direction)[mask].sum())

    def class_stats(self, selection: Selection) -> pd.Series:
        """Return the size and edge volume of a set of nodes.

        Works for any selection, including combinations of several columns
        that :attr:`GraphStats.classes` does not tabulate.

        Parameters
        ----------
        selection : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to describe; see :meth:`members`.

        Returns
        -------
        Series
            ``count``, ``prevalence``, ``vol_out`` and ``vol_in``, named after
            the selection when it is a string or a class.
        """
        mask = self._mask(selection)
        count = int(mask.sum())
        values: dict[str, Any] = {
            "count": count,
            "prevalence": count / self.n_nodes if self.n_nodes else 0.0,
            "vol_out": self.volume(mask, "out"),
            "vol_in": self.volume(mask, "in"),
        }
        name = selection if isinstance(selection, str) else None
        if isinstance(selection, ClassSpec):
            name = repr(selection)
        return pd.Series(values, name=name, dtype=object)

    def _mask(self, selection: Selection) -> npt.NDArray[np.bool_]:
        # Masks are only read, so a boolean array of the right shape is used as is.
        if isinstance(selection, np.ndarray) and selection.dtype == np.bool_:
            if selection.shape != (self.n_nodes,):
                raise ValueError(f"mask must have shape ({self.n_nodes},), got {selection.shape}")
            return selection
        if isinstance(selection, pd.Index):
            mask = np.zeros(self.n_nodes, dtype=bool)
            mask[self._id_positions(selection)] = True
            return mask
        if (
            isinstance(selection, pd.Series)
            and selection.dtype == np.bool_
            and selection.index.equals(self.ids)
        ):
            return selection.to_numpy()
        if isinstance(selection, ClassSpec):
            return selection.mask(self.nodes)
        if isinstance(selection, str):
            result = self.nodes.eval(selection)
            if not isinstance(result, pd.Series):
                raise ValueError(f"{selection!r} does not evaluate to a column")
            return _as_bool(result, selection)
        if isinstance(selection, pd.Series):
            if not selection.index.equals(self.ids):
                if not (selection.index.is_unique and self.ids.isin(selection.index).all()):
                    raise ValueError(
                        "a boolean Series must be indexed by node id; "
                        "pass .to_numpy() to select by position instead"
                    )
                selection = selection.reindex(self.ids)
            return _as_bool(selection, "selection")
        mask = _as_bool(pd.Series(np.asarray(selection)), "selection")
        if mask.shape != (self.n_nodes,):
            raise ValueError(f"mask must have shape ({self.n_nodes},), got {mask.shape}")
        return mask

    # ------------------------------------------------------------------
    # Hop queries

    def distance_to(
        self,
        anchors: Selection,
        *,
        max_hops: int | None = None,
        candidates: Selection | None = None,
        direction: SearchDirection = "out",
        strategy: str = "auto",
        engine: str | None = None,
    ) -> pd.Series:
        """Return the number of hops from each node to its nearest anchor.

        A query planner chooses between one search outward from the anchors,
        whose cost is bounded by the number of edges however many nodes are
        asked about, separate searches from each candidate, and a
        bidirectional mix of the two. The plan used is attached to the result
        as ``result.attrs["plan"]``; see :meth:`explain` and
        ``docs/theory.md``.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to measure distance to; see :meth:`members`. Anchors
            are at distance 0.
        max_hops : int, optional
            Search at most this many hops; nodes farther away are reported
            as missing. ``None`` searches the whole graph.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`members`. The result is
            indexed by their ids. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            Which paths count. ``"out"`` follows edges forward from each node
            (can this node reach an anchor?), ``"in"`` follows them backward
            (can an anchor reach this node?), and ``"both"`` ignores
            direction.
        strategy : {"auto", "anchors", "candidates", "bidirectional"}, default "auto"
            How to search. ``"auto"`` lets the planner pick the cheapest;
            see :meth:`explain`.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the search. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        Series
            Nullable ``Int64`` hop counts indexed by node id, named
            ``"distance"``; ``<NA>`` where no anchor is within reach.

        See Also
        --------
        has_within : Whether an anchor lies within ``k`` hops.
        features : Distance and reach columns for several anchor sets.
        explain : The plan a query would use.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm", "Dewey"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey", "Jamie"]})
        >>> nodes = pd.DataFrame({"id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"],
        ...                       "genius": [False, False, True, False, False]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> g.distance_to("genius")
        id
        Francis       2
        Reese         1
        Malcolm       0
        Dewey      <NA>
        Jamie      <NA>
        Name: distance, dtype: Int64

        Ignoring direction, Malcolm is, of course, in the middle:

        >>> g.distance_to("genius", direction="both").tolist()
        [2, 1, 0, 1, 2]
        """
        if max_hops is not None:
            _check_hops(max_hops, "max_hops")
        distance, index, plan = self._reach(
            anchors,
            max_hops,
            candidates,
            direction=direction,
            strategy=strategy,
            engine=engine,
            query="distance_to",
        )
        values = pd.arrays.IntegerArray(distance, distance == UNREACHED)
        result = pd.Series(values, index=index, name="distance")
        result.attrs["plan"] = plan
        return result

    def has_within(
        self,
        anchors: Selection,
        k: int,
        *,
        candidates: Selection | None = None,
        direction: SearchDirection = "out",
        strategy: str = "auto",
        engine: str | None = None,
    ) -> pd.Series:
        """Return whether an anchor lies within `k` hops of each node.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to look for; see :meth:`members`. An anchor is within
            0 hops of itself.
        k : int
            Largest number of hops allowed.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`members`. The result is
            indexed by their ids. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            Which paths count. ``"out"`` follows edges forward from each node
            (can this node reach an anchor?), ``"in"`` follows them backward
            (can an anchor reach this node?), and ``"both"`` ignores
            direction.
        strategy : {"auto", "anchors", "candidates", "bidirectional"}, default "auto"
            How to search. ``"auto"`` lets the planner pick the cheapest;
            see :meth:`explain`.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the search. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        Series
            Booleans indexed by node id, named ``"within_{k}"``, with the plan
            used in ``attrs["plan"]``.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey"]})
        >>> nodes = pd.DataFrame({"id": ["Francis", "Reese", "Malcolm", "Dewey"],
        ...                       "in_trouble": [False, False, False, True]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> g.has_within("in_trouble", 2)
        id
        Francis    False
        Reese       True
        Malcolm     True
        Dewey       True
        Name: within_2, dtype: bool

        Restrict the question to some nodes:

        >>> g.has_within("in_trouble", 1, candidates=g.nodes.index != "Dewey").tolist()
        [False, False, True]
        """
        _check_hops(k, "k")
        distance, index, plan = self._reach(
            anchors,
            k,
            candidates,
            direction=direction,
            strategy=strategy,
            engine=engine,
            query="has_within",
        )
        result = pd.Series(distance != UNREACHED, index=index, name=f"within_{k}")
        result.attrs["plan"] = plan
        return result

    def has_within_array(
        self,
        anchors: npt.ArrayLike,
        k: int,
        candidates: npt.ArrayLike | None = None,
        *,
        direction: SearchDirection = "out",
        engine: str | None = None,
    ) -> npt.NDArray[np.bool_]:
        """Return whether an anchor lies within `k` hops, as a plain NumPy array.

        The low-latency twin of :meth:`has_within` for loops that ask many
        small questions of one graph, such as a robot's perception cycle. It
        takes and returns arrays of internal node numbers, builds no pandas
        objects and runs no query planner: it always searches outward from the
        anchors, which is exact and costs at most one pass over the edges. On a
        graph of a few thousand nodes it answers in tens of microseconds,
        against about a hundred more for :meth:`has_within`. Prefer
        :meth:`has_within` when the graph is large and `candidates` are few, so
        that the planner can search from the candidates instead.

        Parameters
        ----------
        anchors : array-like of bool or int
            Internal numbers of the anchor nodes, or a boolean mask over every
            node. :meth:`to_internal` converts node ids.
        k : int
            Hop limit.
        candidates : array-like of int, optional
            Internal numbers of the nodes to answer for; the result follows
            their order. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            As in :meth:`has_within`.
        engine : {"auto", "numpy", "numba"}, optional
            As in :meth:`has_within`.

        Returns
        -------
        numpy.ndarray of bool

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
        >>> g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": [0, 1, 2, 3]}))
        >>> g.has_within_array([3], 2).tolist()
        [False, True, True, True]
        >>> g.has_within_array([3], 2, candidates=[0, 2]).tolist()
        [False, True]
        """
        _check_hops(k, "k")
        fast = self._handle_query("has_within", anchors, k, candidates, direction, engine, np.bool_)
        if fast is not None:
            return fast
        return self._anchor_search(
            anchors,
            k,
            direction,
            engine,
            lambda labels: self._pick(labels, candidates) != UNREACHED,
        )

    def distance_to_array(
        self,
        anchors: npt.ArrayLike,
        max_hops: int | None = None,
        candidates: npt.ArrayLike | None = None,
        *,
        direction: SearchDirection = "out",
        engine: str | None = None,
    ) -> npt.NDArray[np.int64]:
        """Return hops to the nearest anchor, as a plain NumPy array.

        The array twin of :meth:`distance_to`, with the same trade-offs as
        :meth:`has_within_array`.

        Parameters
        ----------
        anchors : array-like of bool or int
            Internal numbers of the anchor nodes, or a boolean mask over every
            node.
        max_hops : int, optional
            Search at most this many hops; ``None`` searches the whole graph.
        candidates : array-like of int, optional
            Internal numbers of the nodes to answer for; ``None`` answers for
            every node.
        direction : {"out", "in", "both"}, default "out"
            As in :meth:`distance_to`.
        engine : {"auto", "numpy", "numba"}, optional
            As in :meth:`distance_to`.

        Returns
        -------
        numpy.ndarray of int64
            Hop counts, -1 where no anchor is within reach.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": [0, 1, 2], "dst": [1, 2, 3]})
        >>> g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": [0, 1, 2, 3]}))
        >>> g.distance_to_array([3]).tolist()
        [3, 2, 1, 0]
        """
        if max_hops is not None:
            _check_hops(max_hops, "max_hops")
        limit = -1 if max_hops is None else max_hops
        fast = self._handle_query(
            "distance", anchors, limit, candidates, direction, engine, np.int64
        )
        if fast is not None:
            return fast
        return self._anchor_search(
            anchors,
            max_hops,
            direction,
            engine,
            lambda labels: self._pick(labels, candidates).copy(),
        )

    @cached_property
    def _handles(self) -> dict[str, Any]:
        return {}

    def _handle_query(
        self,
        name: str,
        anchors: npt.ArrayLike,
        limit: int,
        candidates: npt.ArrayLike | None,
        direction: SearchDirection,
        engine: str | None,
        dtype: type,
    ) -> npt.NDArray[Any] | None:
        """Answer an array query in one call on a Rust handle, or None if it does not qualify.

        Qualifying means the rust engine, int32 adjacency, and anchors and
        candidates that are already contiguous int64 (or boolean, for
        candidates) arrays; anything else takes the general path.
        """
        if (engine or get_option("compute.engine")) != "rust":
            return None
        handles = self._handles
        handle = handles.get(direction, False)
        if handle is False:
            from spiderpandas._engines import rust_engine

            backward, forward = self._adjacencies(direction)
            handle = handles[direction] = rust_engine.make_handle(
                backward.indptr, backward.indices, forward.indptr, forward.indices
            )
        if handle is None:
            return None
        if (
            type(anchors) is not np.ndarray
            or anchors.dtype != np.int64
            or anchors.ndim != 1
            or not anchors.flags.c_contiguous
        ):
            return None
        mask = positions = None
        if candidates is not None:
            if (
                type(candidates) is not np.ndarray
                or candidates.ndim != 1
                or not candidates.flags.c_contiguous
            ):
                return None
            if candidates.dtype == np.bool_:
                mask = candidates.view(np.uint8)
            elif candidates.dtype == np.int64:
                positions = candidates
            else:
                return None
        raw = getattr(handle, name)(anchors, limit, mask, positions)
        return np.frombuffer(raw, dtype=dtype)

    def _anchor_search(
        self,
        anchors: npt.ArrayLike,
        max_hops: int | None,
        direction: SearchDirection,
        engine: str | None,
        finish: Callable[[npt.NDArray[np.int64]], npt.NDArray[Any]],
    ) -> npt.NDArray[Any]:
        """One search from the anchors, handing its labels to `finish` before they are reused."""
        sources = self._node_numbers(anchors, "anchors")
        kernels = get_engine(engine or get_option("compute.engine"))
        backward, forward = self._adjacencies(direction)
        pool = self._workspace_pool  # the body of `_workspace`, without its overhead
        workspace = pool.pop() if pool else Workspace(self.n_nodes)
        try:
            found = kernels.multi_source_bfs(
                backward.indptr,
                backward.indices,
                sources,
                max_hops,
                workspace,
                transpose=(forward.indptr, forward.indices),
                threads=get_option("compute.threads"),
            )
            return finish(found.distance)
        finally:
            workspace.reset_labels()
            pool.append(workspace)

    def _pick(
        self, labels: npt.NDArray[np.int64], candidates: npt.ArrayLike | None
    ) -> npt.NDArray[np.int64]:
        if candidates is None:
            return labels
        if isinstance(candidates, np.ndarray) and candidates.dtype == np.bool_:
            if candidates.shape != (self.n_nodes,):
                raise ValueError(
                    f"a boolean candidates mask needs one entry per node ({self.n_nodes})"
                )
            return labels[candidates]  # a mask indexes directly, without flatnonzero
        return labels[self._node_numbers(candidates, "candidates")]

    def _node_numbers(self, nodes: npt.ArrayLike, name: str) -> npt.NDArray[np.int64]:
        """Return internal node numbers from a boolean mask or an integer array, checked."""
        array = np.asarray(nodes)
        if array.dtype == np.bool_:
            if array.shape != (self.n_nodes,):
                raise ValueError(f"a boolean {name} mask needs one entry per node ({self.n_nodes})")
            return np.flatnonzero(array)
        if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
            raise TypeError(f"{name} must be a boolean mask or a 1-d array of integers")
        if array.size and (array.min() < 0 or array.max() >= self.n_nodes):
            raise IndexError(f"{name} holds a node number outside 0..{self.n_nodes - 1}")
        return array.astype(np.int64, copy=False)

    def prepare_anchors(
        self, anchors: Selection, *, direction: SearchDirection = "out"
    ) -> PreparedAnchors:
        """Prepare an anchor set for many :meth:`has_within` queries.

        Workloads often hold the anchors fixed, such as a sanctions list or a
        set of flagged accounts, while the candidates change from query to
        query. Preparing the anchors does the work that depends only on them
        once, so each query costs time in its candidates rather than in the
        anchors.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to look for; see :meth:`members`.
        direction : {"out", "in", "both"}, default "out"
            Which paths count; see :meth:`has_within`.

        Returns
        -------
        PreparedAnchors

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey"]})
        >>> g = spd.Graph.from_pandas(edges)
        >>> trouble = g.prepare_anchors(pd.Index(["Dewey"]))
        >>> trouble.has_within(2, candidates=pd.Index(["Francis", "Reese"])).tolist()
        [False, True]
        """
        from spiderpandas.prepared import PreparedAnchors

        if direction not in _REVERSED:
            raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")
        return PreparedAnchors(self, anchors, direction)

    def count_within(
        self,
        anchors: Selection,
        k: int,
        *,
        candidates: Selection | None = None,
        direction: SearchDirection = "out",
        strategy: str = "auto",
        engine: str | None = None,
    ) -> pd.Series:
        """Return how many distinct anchors lie within `k` hops of each node.

        In fraud and epidemiology terms, this is a node's *exposure*: how many
        flagged accounts, or known cases, are close to it. Unlike reach,
        counting cannot stop at the first anchor, so the planner chooses
        between one search per anchor, whose cost grows with the number of
        anchors, and one search per candidate; see :meth:`explain`.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to count; see :meth:`members`. An anchor counts itself.
        k : int
            Largest number of hops allowed.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`members`. The result is
            indexed by their ids. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            Which paths count; see :meth:`distance_to`.
        strategy : {"auto", "anchors", "candidates"}, default "auto"
            How to search. ``"auto"`` lets the planner pick the cheaper.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the searches. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        Series
            Counts indexed by node id, named ``"count_within_{k}"``, with the
            plan used in ``attrs["plan"]``.

        See Also
        --------
        count_walks : Walks, rather than distinct anchors, of exactly ``k`` hops.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Hal", "Hal", "Malcolm", "Reese"],
        ...                       "dst": ["Malcolm", "Reese", "Dewey", "Dewey"]})
        >>> nodes = pd.DataFrame({"id": ["Hal", "Malcolm", "Reese", "Dewey"],
        ...                       "in_trouble": [False, True, True, True]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> g.count_within("in_trouble", 2)
        id
        Hal        3
        Malcolm    2
        Reese      2
        Dewey      1
        Name: count_within_2, dtype: int64
        """
        _check_hops(k, "k")
        counts, index, plan = self._count(
            anchors, [k], candidates, direction=direction, strategy=strategy, engine=engine
        )
        result = pd.Series(counts[:, 0], index=index, name=f"count_within_{k}")
        result.attrs["plan"] = plan
        return result

    def count_walks(
        self,
        anchors: Selection,
        k: int,
        *,
        candidates: Selection | None = None,
        direction: SearchDirection = "out",
    ) -> pd.Series:
        """Return the number of walks of exactly `k` edges ending at an anchor.

        Walks may revisit nodes, and parallel edges count separately, so this
        weights an anchor by how many ways there are to reach it. The counts
        are ``A**k @ anchors`` for the adjacency matrix ``A``, computed with
        `k` sparse matrix-vector products over every node at once.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes walks must end at; see :meth:`members`.
        k : int
            Exact walk length. ``k = 0`` marks the anchors themselves.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`members`. The result is
            indexed by their ids. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            Which paths count; see :meth:`distance_to`.

        Returns
        -------
        Series
            ``int64`` counts indexed by node id, named ``"walks_{k}"``.

        Notes
        -----
        Walk counts grow roughly like the branching factor to the power `k`;
        on dense graphs with large `k` they can exceed the ``int64`` range.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Hal", "Hal", "Malcolm", "Reese"],
        ...                       "dst": ["Malcolm", "Reese", "Dewey", "Dewey"]})
        >>> g = spd.Graph.from_pandas(edges)
        >>> g.count_walks(g.ids == "Dewey", 2).tolist()
        [2, 0, 0, 0]
        """
        _check_hops(k, "k")
        matrix = self._walk_matrix(direction)
        walks = self._mask(anchors).astype(np.int64)
        for _ in range(k):
            walks = matrix @ walks
        positions = self._candidate_positions(candidates)
        return pd.Series(walks[positions], index=self.ids[positions], name=f"walks_{k}")

    def path_nodes(
        self,
        sources: Selection,
        targets: Selection,
        *,
        max_hops: int | None = None,
        direction: SearchDirection = "out",
        engine: str | None = None,
    ) -> pd.Series:
        """Return which nodes lie on a walk from a source to a target.

        A node ``v`` is marked when some source reaches it and it reaches some
        target, within `max_hops` edges in total: ``d(S, v) + d(v, T) <=
        max_hops``. Two searches answer this for every node, one outward from
        the sources and one backward from the targets.

        Every path from a source to a target, shortest or not, lies entirely
        inside the marked nodes, so path computations restricted to them give
        the same answers as on the whole graph. This makes the result a safe
        pruning step before, for example,
        ``networkx.betweenness_centrality_subset``.

        Parameters
        ----------
        sources, targets : str, ClassSpec, Index, boolean Series or boolean array-like
            Where walks start and end; see :meth:`members`.
        max_hops : int, optional
            Largest walk length allowed. ``None`` allows any length.
        direction : {"out", "in", "both"}, default "out"
            Which edges a walk follows. ``"out"`` follows edges forward from
            the sources to the targets, ``"in"`` follows them backward, and
            ``"both"`` ignores direction.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the searches. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        Series
            Booleans indexed by node id, named ``"on_path"``.

        Notes
        -----
        The marked nodes are a superset of the nodes on shortest source-target
        paths: a node on a longer detour between a source and a target is
        marked too. Pruning helps when sources and targets are few or poorly
        connected. In a graph whose sources and targets share one large
        strongly connected component, nearly every node is marked.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm", "Dewey", "Hal"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey", "Jamie", "Malcolm"]})
        >>> g = spd.Graph.from_pandas(edges)
        >>> g.path_nodes(g.ids == "Francis", g.ids == "Dewey")
        id
        Francis     True
        Reese       True
        Malcolm     True
        Dewey       True
        Hal        False
        Jamie      False
        Name: on_path, dtype: bool

        Within 2 hops, only Hal's route to Dewey is short enough:

        >>> on_path = g.path_nodes(g.ids.isin(["Francis", "Hal"]), g.ids == "Dewey", max_hops=2)
        >>> on_path[on_path].index.tolist()
        ['Malcolm', 'Dewey', 'Hal']
        """
        if max_hops is not None:
            _check_hops(max_hops, "max_hops")
        if direction not in _REVERSED:
            raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")
        # Distance from the sources runs against the walk direction's search.
        from_sources = self._search(
            sources, max_hops=max_hops, direction=_REVERSED[direction], engine=engine
        ).distance
        to_targets = self._search(
            targets, max_hops=max_hops, direction=direction, engine=engine
        ).distance
        on_path = (from_sources != UNREACHED) & (to_targets != UNREACHED)
        if max_hops is not None:
            on_path &= from_sources + to_targets <= max_hops
        return pd.Series(on_path, index=self.ids, name="on_path")

    def explain(
        self,
        anchors: Selection,
        k: int | None = None,
        *,
        query: str | None = None,
        candidates: Selection | None = None,
        direction: SearchDirection = "out",
        strategy: str = "auto",
        engine: str | None = None,
    ) -> QueryPlan:
        """Return the plan for a reach, distance or count query, without running it.

        The planner estimates how many adjacency entries each way of
        answering would read, from statistics kept at load time and the
        exact degrees of the anchors and candidates, and picks the cheapest.

        Parameters
        ----------
        anchors : str, ClassSpec, Index, boolean Series or boolean array-like
            The nodes to search for; see :meth:`members`.
        k : int, optional
            Hop limit: `k` of :meth:`has_within` and :meth:`count_within`, or
            `max_hops` of :meth:`distance_to`. ``None`` means unlimited.
        query : {"has_within", "distance_to", "count_within"}, optional
            Query to plan. Defaults to ``"has_within"`` when `k` is given and
            ``"distance_to"`` otherwise. Exact distances and counts rule out
            bidirectional search, which only settles reach.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`members`. The result is
            indexed by their ids. ``None`` answers for every node.
        direction : {"out", "in", "both"}, default "out"
            Which paths count. ``"out"`` follows edges forward from each node
            (can this node reach an anchor?), ``"in"`` follows them backward
            (can an anchor reach this node?), and ``"both"`` ignores
            direction.
        strategy : {"auto", "anchors", "candidates", "bidirectional"}, default "auto"
            How to search. ``"auto"`` lets the planner pick the cheapest;
            see :meth:`explain`.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the search. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        QueryPlan
            Prints as a table of the options considered; ``plan.strategy``
            names the choice and ``plan.costs()`` returns the table as a
            DataFrame.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm", "Dewey"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey", "Jamie"]})
        >>> nodes = pd.DataFrame({"id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"],
        ...                       "in_trouble": [False, True, True, True, True]})
        >>> g = spd.Graph.from_pandas(edges, nodes)

        Everyone but Francis is in trouble, so asking about Francis alone is
        cheapest from Francis's side:

        >>> g.explain("in_trouble", 2, candidates=g.nodes.index == "Francis").strategy
        'candidates'
        >>> g.explain("in_trouble", 2).strategy
        'anchors'
        """
        if k is not None:
            _check_hops(k, "k")
        if query is None:
            query = "has_within" if k is not None else "distance_to"
        anchor_positions = self._positions(anchors)
        positions = self._candidate_positions(candidates)
        if query == "count_within":
            return self._plan(anchor_positions, positions, k, direction, strategy, engine, query)
        live, inputs = self._reach_inputs(anchor_positions, positions, direction)
        return self._plan(
            anchor_positions, positions[live], k, direction, strategy, engine, query, inputs
        )

    def _candidate_positions(self, candidates: Selection | None) -> npt.NDArray[np.int64]:
        if candidates is None:
            return np.arange(self.n_nodes, dtype=np.int64)
        return self._positions(candidates)

    def _positions(self, selection: Selection) -> npt.NDArray[np.int64]:
        """Positions of the selected nodes: in the given order for an Index, else in ids order."""
        if isinstance(selection, pd.Index):
            return self._id_positions(selection)
        return np.flatnonzero(self._mask(selection)).astype(np.int64)

    def _id_positions(self, ids: pd.Index) -> npt.NDArray[np.int64]:
        # A lookup costs time in the number of ids; a mask costs a pass over every node.
        positions = self.ids.get_indexer(ids)
        if (positions < 0).any():
            missing = list(ids[positions < 0][:_MAX_REPORTED])
            raise KeyError(f"not node ids: {missing}")
        return positions.astype(np.int64, copy=False)

    def _plan(
        self,
        anchor_positions: npt.NDArray[np.integer],
        positions: npt.NDArray[np.int64],
        max_hops: int | None,
        direction: SearchDirection,
        strategy: str,
        engine: str | None,
        query: str,
        inputs: dict[str, Any] | None = None,
    ) -> QueryPlan:
        if query == "has_within" and max_hops is None:
            raise ValueError("has_within needs a hop limit k")
        return plan_query(
            query=query,
            max_hops=max_hops,
            direction=direction,
            engine=get_engine(engine or get_option("compute.engine")).name,
            strategy=strategy,
            **(inputs or self._plan_inputs(anchor_positions, positions, direction)),
        )

    def _plan_inputs(
        self,
        anchor_positions: npt.NDArray[np.integer],
        positions: npt.NDArray[np.int64],
        direction: SearchDirection,
        anchored: npt.NDArray[np.bool_] | None = None,
    ) -> dict[str, Any]:
        """Graph and node-set sizes the cost model needs.

        Every input is computed from the anchors' and candidates' positions,
        so planning costs time proportional to their number, not to the
        graph. `anchored` flags the components that hold an anchor; see
        :meth:`_reach_inputs`.
        """
        backward, _ = self._adjacencies(direction)
        back_degree, fwd_degree = self._search_degrees(direction)
        if anchored is None:
            anchored = self._anchored_components(anchor_positions)
        return {
            "n_nodes": self.n_nodes,
            "n_entries": int(backward.nnz),
            "n_anchors": len(anchor_positions),
            "anchor_volume": int(back_degree[anchor_positions].sum()),
            "n_candidates": len(positions),
            "candidate_volume": int(fwd_degree[positions].sum()),
            "branching_factor": self._branching_factor(direction),
            "anchor_region_entries": int(self._component_entries(direction)[anchored].sum()),
            "threads": get_option("compute.threads"),
        }

    def _anchored_components(
        self, anchor_positions: npt.NDArray[np.integer]
    ) -> npt.NDArray[np.bool_]:
        """Whether each weakly connected component holds an anchor."""
        anchored = np.zeros(self._n_components, dtype=bool)
        if self._n_components == 1:  # no need to look each anchor up
            anchored[0] = len(anchor_positions) > 0
            return anchored
        anchored[self._components[anchor_positions]] = True
        return anchored

    def _component_entries(self, direction: SearchDirection) -> npt.NDArray[np.int64]:
        """Entries of the searched adjacency in each weakly connected component."""
        # A component's out- and in-adjacency hold the same pairs; only "both" differs.
        cache = self._component_entry_cache
        undirected = direction == "both"
        if undirected not in cache:
            cache[undirected] = np.bincount(
                self._components,
                weights=self._search_degrees(direction)[0],
                minlength=self._n_components,
            ).astype(np.int64)
        return cache[undirected]

    def _reach_inputs(
        self,
        anchor_positions: npt.NDArray[np.integer],
        positions: npt.NDArray[np.int64],
        direction: SearchDirection,
    ) -> tuple[npt.NDArray[np.bool_] | slice, dict[str, Any]]:
        """Which candidates share a component with an anchor, and the planner inputs for them.

        No path leaves a weakly connected component, so candidates in a
        component without anchors are unreached without a search, and every
        search, from either side, stays within the anchors' components. When
        every component holds an anchor, the selection is ``slice(None)``.
        """
        anchored = self._anchored_components(anchor_positions)
        live: npt.NDArray[np.bool_] | slice = (
            slice(None) if anchored.all() else anchored[self._components[positions]]
        )
        searched = positions[live]
        inputs = self._plan_inputs(anchor_positions, searched, direction, anchored)
        inputs["n_isolated"] = len(positions) - len(searched)
        return live, inputs

    def _reach(
        self,
        anchors: Selection,
        max_hops: int | None,
        candidates: Selection | None,
        *,
        direction: SearchDirection,
        strategy: str,
        engine: str | None,
        query: str,
    ) -> tuple[npt.NDArray[np.int64], pd.Index, QueryPlan]:
        anchor_positions = self._positions(anchors)
        positions = self._candidate_positions(candidates)
        live, inputs = self._reach_inputs(anchor_positions, positions, direction)
        searched = positions[live]
        plan = self._plan(
            anchor_positions, searched, max_hops, direction, strategy, engine, query, inputs
        )
        distance = np.full(len(positions), UNREACHED, dtype=np.int64)
        if not len(searched):
            return distance, self.ids[positions], plan
        with self._workspace() as workspace:
            if (
                strategy == "auto"
                and plan.chosen.forward_hops != 0
                and len(searched) >= _sequential.MIN_CANDIDATES
                and get_option("planner.adaptive")
            ):
                distance[live], plan = self._reach_adaptive(
                    plan, anchor_positions, searched, inputs, workspace
                )
                return distance, self.ids[positions], plan
            kernels = get_engine(plan.engine)
            backward, forward = self._adjacencies(direction)
            if strategy == "auto" and plan.chosen.forward_hops != 0:
                labels, plan = self._anchors_first(plan, anchor_positions, workspace)
            else:
                labels = self._from_anchors(
                    kernels, direction, anchor_positions, plan.chosen.backward_hops, workspace
                ).distance
            option = plan.final
            if option.forward_hops == 0:
                distance[live] = labels[searched]
            else:
                distance[live] = kernels.per_candidate_bfs(
                    forward.indptr,
                    forward.indices,
                    labels,
                    searched,
                    max_hops,
                    option.forward_hops,
                    query == "has_within",
                    workspace,
                    threads=forward_threads(plan, option),
                ).distance
        return distance, self.ids[positions], plan

    def _anchors_first(
        self,
        plan: QueryPlan,
        anchor_positions: npt.NDArray[np.integer],
        workspace: Workspace,
    ) -> tuple[npt.NDArray[np.int64], QueryPlan]:
        """Search from the anchors within the chosen plan's estimated cost, then finish.

        Returns labels for the option recorded in ``plan.anchor_search``:
        exact distances to the hop limit when the search finished, or up to
        the depth that option searches from the anchors.
        """
        kernels = get_engine(plan.engine)
        direction: SearchDirection = plan.direction  # type: ignore[assignment]
        budget = anchor_search_budget(plan, ANCHOR_SEARCH_BUDGET)
        found = self._from_anchors(
            kernels, direction, anchor_positions, plan.max_hops, workspace, max_entries=budget
        )
        labels = found.distance
        if not found.truncated:
            chosen = next(o for o in plan.options if o.strategy == "anchors")
        elif found.layers >= _depth(plan.chosen):
            chosen = _split(plan, found.layers)
        else:
            chosen = plan.chosen
            labels = self._from_anchors(
                kernels, direction, anchor_positions, chosen.backward_hops, workspace
            ).distance
        record = AnchorSearch(
            budget=budget,
            entries_read=found.edges_scanned,
            depth=found.layers,
            finished=not found.truncated,
            chosen=chosen,
        )
        return labels, dataclasses.replace(plan, anchor_search=record)

    @contextmanager
    def _workspace(self) -> Iterator[Workspace]:
        """Lend a search workspace from the graph's pool, cleared when returned.

        Each concurrent query takes its own workspace, so none sees another's
        labels; a pool holds one per query that ever ran at the same time.
        """
        pool = self._workspace_pool
        try:
            workspace = pool.pop()
        except IndexError:
            workspace = Workspace(self.n_nodes)
        try:
            yield workspace
        finally:
            workspace.reset_labels()
            pool.append(workspace)

    @cached_property
    def _workspace_pool(self) -> list[Workspace]:
        return []

    def _reach_adaptive(
        self,
        plan: QueryPlan,
        anchor_positions: npt.NDArray[np.integer],
        positions: npt.NDArray[np.int64],
        inputs: dict[str, Any],
        workspace: Workspace,
    ) -> tuple[npt.NDArray[np.int64], QueryPlan]:
        """Answer the candidates in batches, replanning when they hit too rarely.

        Every split gives exact answers, so switching part-way changes only
        the cost. A switch is triggered by Wald's sequential test, or once
        the entries read reach the estimated cost of the cheapest deeper
        split, which bounds the work at about twice the cheaper of the two.
        """
        direction: SearchDirection = plan.direction  # type: ignore[assignment]
        kernels = get_engine(plan.engine)
        backward, forward = self._adjacencies(direction)
        inputs = dict(inputs)
        fwd_degree = self._search_degrees(direction)[1]
        kappa = max(plan.branching_factor, 1.0)
        reach_only = plan.query == "has_within"

        def plan_for(pending: npt.NDArray[np.int64], scale: float) -> QueryPlan:
            inputs["n_candidates"] = len(pending)
            inputs["candidate_volume"] = int(fwd_degree[positions[pending]].sum())
            return plan_query(
                query=plan.query,
                max_hops=plan.max_hops,
                direction=plan.direction,
                engine=plan.engine,
                hit_rate_scale=scale,
                **inputs,
            )

        rng = np.random.default_rng(0)
        distance = np.full(len(positions), UNREACHED, dtype=np.int64)
        answered = np.zeros(len(positions), dtype=bool)
        pending = np.arange(len(positions), dtype=np.int64)
        current, option, scale = plan, plan.chosen, 1.0
        replans: list[Replan] = []
        while True:
            labels = self._from_anchors(
                kernels, direction, anchor_positions, option.backward_hops, workspace
            ).distance
            if option.forward_hops == 0:
                distance[pending] = labels[positions[pending]]
                break
            expected = option.hit_rate or 0.0
            budget = min(
                (o.estimated_entries for o in current.options if _deeper(o, option)),
                default=math.inf,
            )
            test = _switch_test(expected, option, lambda r, p=pending, s=scale: plan_for(p, s * r))
            # Entries each candidate's search can read: the conditional test's covariate.
            reach_per_degree = (
                inputs["anchor_region_entries"]
                if option.forward_hops is None
                else _growth(kappa, option.forward_hops)
            )
            groups = (
                _sequential.batches(pending, rng)
                if test is not None or budget < math.inf
                else iter([pending])
            )
            hits = entries = 0
            switched = False
            for batch in groups:
                found = kernels.per_candidate_bfs(
                    forward.indptr,
                    forward.indices,
                    labels,
                    positions[batch],
                    plan.max_hops,
                    option.forward_hops,
                    reach_only,
                    workspace,
                    threads=forward_threads(current, option),
                )
                distance[batch] = found.distance
                answered[batch] = True
                hit = found.distance != UNREACHED
                hits += int(np.count_nonzero(hit))
                entries += found.edges_scanned
                trigger = None
                if test is not None:
                    reach = np.minimum(
                        fwd_degree[positions[batch]] * reach_per_degree,
                        inputs["anchor_region_entries"],
                    )
                    verdict = test.observe(hit, reach, found.edges_scanned)
                    if verdict is not None:
                        test = None
                    if verdict == "switch":
                        trigger = "sequential test"
                if trigger is None and entries >= budget:
                    trigger, budget = "budget", 2 * budget
                if trigger is None:
                    continue
                remaining = np.flatnonzero(~answered)
                if not len(remaining):
                    break
                # One planned search's worth of prior keeps the rate positive.
                observed = (hits + 1) / (entries + 1 / expected) if expected else 0.0
                rescaled = scale * observed / expected if expected else scale
                candidate = plan_for(remaining, rescaled)
                switch = _deeper(candidate.chosen, option)
                replans.append(
                    Replan(
                        after=int(np.count_nonzero(answered)),
                        trigger=trigger,
                        expected_rate=expected,
                        observed_rate=observed,
                        chosen=candidate.chosen if switch else option,
                    )
                )
                if switch:
                    current, option, scale, pending = (
                        candidate,
                        candidate.chosen,
                        rescaled,
                        remaining,
                    )
                    switched = True
                    break
            if not switched:
                break
        return distance, dataclasses.replace(plan, replans=tuple(replans))

    def _count(
        self,
        anchors: Selection,
        limits: list[int],
        candidates: Selection | None,
        *,
        direction: SearchDirection,
        strategy: str,
        engine: str | None,
    ) -> tuple[npt.NDArray[np.int64], pd.Index, QueryPlan]:
        """Distinct anchors within each of several hop limits, one column per limit."""
        anchor_mask = self._mask(anchors)
        positions = self._candidate_positions(candidates)
        hop_limits = np.array(sorted(limits), dtype=np.int64)
        plan = self._plan(
            np.flatnonzero(anchor_mask),
            positions,
            int(hop_limits[-1]),
            direction,
            strategy,
            engine,
            "count_within",
        )
        kernels = get_engine(plan.engine)
        backward, forward = self._adjacencies(direction)
        if plan.strategy == "anchors":
            counts = kernels.count_from_anchors(
                backward.indptr,
                backward.indices,
                np.flatnonzero(anchor_mask),
                hop_limits,
                self.n_nodes,
            ).counts[positions]
        else:
            counts = kernels.count_from_candidates(
                forward.indptr,
                forward.indices,
                anchor_mask,
                positions,
                hop_limits,
                threads=forward_threads(plan),
            ).counts
        return counts, self.ids[positions], plan

    def features(
        self,
        anchors: Mapping[str, Selection],
        ks: Iterable[int] = (1, 2, 3),
        *,
        counts: bool = False,
        direction: SearchDirection = "out",
        engine: str | None = None,
    ) -> pd.DataFrame:
        """Build hop-proximity feature columns for one or more anchor sets.

        Each anchor set costs one search, however many values of `k` are
        requested, plus one counting pass when `counts` is set.

        Parameters
        ----------
        anchors : mapping of str to selection
            Feature prefix to anchor set, for example
            ``{"fraud": "is_fraud", "dead": spd.cls(status="dead")}``.
        ks : iterable of int, default (1, 2, 3)
            Hop limits for the ``within`` and ``count`` columns. Distances are
            searched up to ``max(ks)`` hops.
        counts : bool, default False
            Also add ``{prefix}_count_{k}`` columns: distinct anchors within
            ``k`` hops, as in :meth:`count_within`.
        direction : {"out", "in", "both"}, default "out"
            Which paths count; see :meth:`distance_to`.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the search. Defaults to the ``compute.engine``
            option; see :func:`spiderpandas.get_option`.

        Returns
        -------
        DataFrame
            Indexed by node id, with ``{prefix}_distance`` (nullable
            ``Int64``), ``{prefix}_within_{k}`` (bool) and, with `counts`,
            ``{prefix}_count_{k}`` (int64) columns per anchor set.

        Notes
        -----
        When the anchors are a label a model is trained to predict, compute
        these features from training labels only. Features built from all
        labels leak the test set into training, because a node's distance to
        the nearest positive encodes nearby positives' labels.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> edges = pd.DataFrame({"src": ["Francis", "Reese", "Malcolm"],
        ...                       "dst": ["Reese", "Malcolm", "Dewey"]})
        >>> nodes = pd.DataFrame({"id": ["Francis", "Reese", "Malcolm", "Dewey"],
        ...                       "in_trouble": [False, False, False, True]})
        >>> g = spd.Graph.from_pandas(edges, nodes)
        >>> g.features({"trouble": "in_trouble"}, ks=[1, 2])
                 trouble_distance  trouble_within_1  trouble_within_2
        id
        Francis              <NA>             False             False
        Reese                   2             False              True
        Malcolm                 1              True              True
        Dewey                   0              True              True
        """
        hop_limits = sorted(set(ks))
        if not hop_limits:
            raise ValueError("ks must contain at least one hop limit")
        for k in hop_limits:
            _check_hops(k, "ks")
        columns: dict[str, Any] = {}
        for prefix, selection in anchors.items():
            result = self._search(
                selection, max_hops=hop_limits[-1], direction=direction, engine=engine
            )
            reached = result.distance != UNREACHED
            columns[f"{prefix}_distance"] = pd.arrays.IntegerArray(result.distance, ~reached)
            for k in hop_limits:
                columns[f"{prefix}_within_{k}"] = reached & (result.distance <= k)
            if counts:
                tally, _, _ = self._count(
                    selection,
                    hop_limits,
                    None,
                    direction=direction,
                    strategy="auto",
                    engine=engine,
                )
                for j, k in enumerate(hop_limits):
                    columns[f"{prefix}_count_{k}"] = tally[:, j]
        return pd.DataFrame(columns, index=self.ids)

    def _search(
        self,
        anchors: Selection,
        *,
        max_hops: int | None,
        direction: SearchDirection,
        engine: str | None = None,
    ) -> SearchResult:
        kernels = get_engine(engine or get_option("compute.engine"))
        return self._from_anchors(kernels, direction, self._mask(anchors), max_hops)

    def _from_anchors(
        self,
        kernels: Engine,
        direction: SearchDirection,
        sources: npt.NDArray[np.integer] | npt.NDArray[np.bool_],
        max_hops: int | None,
        workspace: Workspace | None = None,
        max_entries: int | None = None,
    ) -> SearchResult:
        """Search outward from `sources` against `direction`.

        Passes the reverse adjacency, so the engine may pull large layers,
        and the ``compute.threads`` option.
        """
        backward, forward = self._adjacencies(direction)
        return kernels.multi_source_bfs(
            backward.indptr,
            backward.indices,
            sources,
            max_hops,
            workspace,
            max_entries=max_entries,
            transpose=(forward.indptr, forward.indices),
            threads=get_option("compute.threads"),
        )

    def _adjacencies(self, direction: SearchDirection) -> tuple[sp.csr_array, sp.csr_array]:
        """Adjacency searched from the anchors, and from the candidates."""
        pair = self._adjacency_pairs.get(direction)
        if pair is None:
            pair = self._adjacency_pairs[direction] = self._build_adjacencies(direction)
        return pair

    @cached_property
    def _adjacency_pairs(self) -> dict[str, tuple[sp.csr_array, sp.csr_array]]:
        return {}

    def _build_adjacencies(self, direction: SearchDirection) -> tuple[sp.csr_array, sp.csr_array]:
        backward = self._search_adjacency(direction)
        forward = (
            backward
            if direction == "both"
            else self._search_adjacency("in" if direction == "out" else "out")
        )
        return backward, forward

    def _branching_factor(self, direction: SearchDirection) -> float:
        if direction != "both":
            return self.stats.branching_factor
        return self._undirected_branching_factor

    @cached_property
    def _undirected_branching_factor(self) -> float:
        degree = self._undirected_degree.astype(np.float64)
        mean = degree.mean() if len(degree) else 0.0
        return float((degree @ degree) / len(degree) / mean) if mean else 0.0

    def _search_adjacency(self, direction: SearchDirection) -> sp.csr_array:
        # A node reaches an anchor along out-edges exactly when the anchor
        # reaches it along in-edges, so "out" queries search the in-adjacency.
        if direction == "out":
            return self.in_csr
        if direction == "in":
            return self.out_csr
        if direction == "both":
            return self._undirected_csr
        raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")

    def _walk_matrix(self, direction: SearchDirection) -> sp.csr_array:
        """Adjacency with edge multiplicities: row v counts the edges leaving v."""
        if direction == "out":
            return self.out_csr
        if direction == "in":
            return self.in_csr
        if direction == "both":
            return self._undirected_walk_csr
        raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")

    @cached_property
    def _undirected_walk_csr(self) -> sp.csr_array:
        # A self-loop is one undirected edge, not one in each direction. The
        # multiplicities are widened first: stored compactly, a sum of two
        # could wrap around.
        out_csr, in_csr = self.out_csr.astype(np.int64), self.in_csr.astype(np.int64)
        diagonal = np.arange(self.n_nodes)
        loops = sp.csr_array((out_csr.diagonal(), (diagonal, diagonal)), shape=out_csr.shape)
        return (out_csr + in_csr - loops).tocsr()

    @cached_property
    def _components(self) -> npt.NDArray[np.int64]:
        """Weakly connected component of each node, computed on first use."""
        try:
            kernels = get_engine(get_option("compute.engine"))
        except ImportError:
            # The option can name a missing engine while this call passed its own
            # engine=. The labels are the same either way, and a query that really
            # needs the missing engine still raises when it resolves its plan.
            kernels = get_engine("numpy")
        return kernels.weak_components(self.out_csr.indptr, self.out_csr.indices)

    @cached_property
    def _n_components(self) -> int:
        return int(self._components.max(initial=-1)) + 1

    @cached_property
    def _component_entry_cache(self) -> dict[bool, npt.NDArray[np.int64]]:
        return {}

    @cached_property
    def _undirected_csr(self) -> sp.csr_array:
        # Searches read only which entries exist: summing the patterns cannot
        # wrap around to an explicit zero, which a sum of compact
        # multiplicities could.
        both = (self.out_csr.astype(bool) + self.in_csr.astype(bool)).tocsr()
        both.sort_indices()
        return both

    # ------------------------------------------------------------------
    # Statistics

    @cached_property
    def stats(self) -> GraphStats:
        """Graph and class statistics; see :class:`GraphStats`."""
        return compute_stats(
            self.nodes,
            self._out_degree,
            self._in_degree,
            n_edges=self.n_edges,
            max_categories=self._max_categories,
        )

    def __repr__(self) -> str:
        n_cols = self.nodes.shape[1]
        plural = "" if n_cols == 1 else "s"
        return (
            f"<spiderpandas.Graph: {self.n_nodes:,} nodes, {self.n_edges:,} edges, "
            f"{n_cols} attribute column{plural}>"
        )


def _check_hops(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _as_bool(values: pd.Series, what: str) -> npt.NDArray[np.bool_]:
    try:
        flags = values.astype("boolean")
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be boolean, got dtype {values.dtype}") from err
    return flags.fillna(False).to_numpy(dtype=bool)


def _require_no_nulls(values: pd.Series, what: str) -> None:
    if values.isna().any():
        raise ValueError(f"{what} contains missing ids")


def _locate(
    index: pd.Index, src: pd.Series, dst: pd.Series
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    s = index.get_indexer(pd.Index(src))
    d = index.get_indexer(pd.Index(dst))
    unknown = pd.concat([src[s < 0], dst[d < 0]]).unique()
    if len(unknown):
        raise ValueError(f"edges refer to ids absent from nodes: {_preview(unknown)}")
    return s, d


def _preview(values: Any) -> str:
    items = pd.Index(values)[:_MAX_REPORTED].tolist()
    more = len(values) - len(items)
    return repr(items) + (f" and {more} more" if more > 0 else "")


def _depth(option: Option) -> float:
    return math.inf if option.backward_hops is None else option.backward_hops


def _split(plan: QueryPlan, depth: int) -> Option:
    """Return the plan's option searching `depth` hops from the anchors, or make one."""
    for option in plan.options:
        if option.backward_hops == depth:
            return option
    forward = None if plan.max_hops is None else plan.max_hops - depth
    name = "candidates" if depth == 0 else "bidirectional"
    return Option(name, depth, forward, math.nan)


def _deeper(option: Option, than: Option) -> bool:
    """Whether `option` searches more hops from the anchors than `than`."""
    return _depth(option) > _depth(than)


def _switch_test(expected: float, option: Option, plan_at: Any) -> Any:
    """Sequential test for `option`, or ``None`` when no hit rate would justify a switch.

    `plan_at(r)` plans the pending candidates with every hit rate scaled by
    ``r``. The test's alternative is the largest power of two ``r`` below 1
    at which the plan moves to a deeper split. ``_sequential.TEST`` picks
    the test, or none.
    """
    if _sequential.TEST is None or not 0 < expected < 1:
        return None
    for j in range(1, 31):
        ratio = 0.5**j
        if _deeper(plan_at(ratio).chosen, option):
            return _sequential.TESTS[_sequential.TEST](expected, expected * ratio)
    return None
