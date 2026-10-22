"""The :class:`Graph` container."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from functools import cached_property
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

from spiderpandas._config import get_option
from spiderpandas._engines import UNREACHED, SearchResult, get_engine
from spiderpandas._planner import QueryPlan, plan_query
from spiderpandas.classes import ClassSpec
from spiderpandas.stats import GraphStats, compute_stats

__all__ = ["Graph"]

Direction = Literal["out", "in"]
SearchDirection = Literal["out", "in", "both"]
Selection = ClassSpec | str | pd.Series | npt.ArrayLike

_MAX_REPORTED = 5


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
        selection : str, ClassSpec, boolean Series or boolean array-like
            The nodes to select. A string is evaluated against :attr:`nodes`
            with :meth:`pandas.DataFrame.eval`, so ``"is_fraud"`` and
            ``"risk == 'high' and age > 30"`` both work. A boolean Series must
            be indexed by node id; an array is taken positionally, in
            :attr:`ids` order. Missing values never select a node.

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
        selection : str, ClassSpec, boolean Series or boolean array-like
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
        selection : str, ClassSpec, boolean Series or boolean array-like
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
        anchors : str, ClassSpec, boolean Series or boolean array-like
            The nodes to measure distance to; see :meth:`members`. Anchors
            are at distance 0.
        max_hops : int, optional
            Search at most this many hops; nodes farther away are reported
            as missing. ``None`` searches the whole graph.
        candidates : str, ClassSpec, boolean Series or boolean array-like, optional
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
        anchors : str, ClassSpec, boolean Series or boolean array-like
            The nodes to look for; see :meth:`members`. An anchor is within
            0 hops of itself.
        k : int
            Largest number of hops allowed.
        candidates : str, ClassSpec, boolean Series or boolean array-like, optional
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
        anchors : str, ClassSpec, boolean Series or boolean array-like
            The nodes to count; see :meth:`members`. An anchor counts itself.
        k : int
            Largest number of hops allowed.
        candidates : str, ClassSpec, boolean Series or boolean array-like, optional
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
        anchors : str, ClassSpec, boolean Series or boolean array-like
            The nodes walks must end at; see :meth:`members`.
        k : int
            Exact walk length. ``k = 0`` marks the anchors themselves.
        candidates : str, ClassSpec, boolean Series or boolean array-like, optional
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
        anchors : str, ClassSpec, boolean Series or boolean array-like
            The nodes to search for; see :meth:`members`.
        k : int, optional
            Hop limit: `k` of :meth:`has_within` and :meth:`count_within`, or
            `max_hops` of :meth:`distance_to`. ``None`` means unlimited.
        query : {"has_within", "distance_to", "count_within"}, optional
            Query to plan. Defaults to ``"has_within"`` when `k` is given and
            ``"distance_to"`` otherwise. Exact distances and counts rule out
            bidirectional search, which only settles reach.
        candidates : str, ClassSpec, boolean Series or boolean array-like, optional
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
        anchor_mask = self._mask(anchors)
        positions = self._candidate_positions(candidates)
        return self._plan(anchor_mask, positions, k, direction, strategy, engine, query)

    def _candidate_positions(self, candidates: Selection | None) -> npt.NDArray[np.int64]:
        if candidates is None:
            return np.arange(self.n_nodes, dtype=np.int64)
        return np.flatnonzero(self._mask(candidates)).astype(np.int64)

    def _plan(
        self,
        anchor_mask: npt.NDArray[np.bool_],
        positions: npt.NDArray[np.int64],
        max_hops: int | None,
        direction: SearchDirection,
        strategy: str,
        engine: str | None,
        query: str,
    ) -> QueryPlan:
        if query == "has_within" and max_hops is None:
            raise ValueError("has_within needs a hop limit k")
        backward, forward = self._adjacencies(direction)
        back_degree = np.diff(backward.indptr)
        fwd_degree = np.diff(forward.indptr)
        return plan_query(
            query=query,
            max_hops=max_hops,
            direction=direction,
            engine=get_engine(engine or get_option("compute.engine")).name,
            n_nodes=self.n_nodes,
            n_entries=int(backward.nnz),
            n_anchors=int(anchor_mask.sum()),
            anchor_volume=int(back_degree[anchor_mask].sum()),
            n_candidates=len(positions),
            candidate_volume=int(fwd_degree[positions].sum()),
            branching_factor=self._branching_factor(direction),
            strategy=strategy,
        )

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
        anchor_mask = self._mask(anchors)
        positions = self._candidate_positions(candidates)
        plan = self._plan(anchor_mask, positions, max_hops, direction, strategy, engine, query)
        kernels = get_engine(plan.engine)
        backward, forward = self._adjacencies(direction)
        option = plan.chosen
        labels = kernels.multi_source_bfs(
            backward.indptr, backward.indices, anchor_mask, option.backward_hops
        ).distance
        if option.forward_hops == 0:
            distance = labels[positions]
        else:
            distance = kernels.per_candidate_bfs(
                forward.indptr,
                forward.indices,
                labels,
                positions,
                max_hops,
                option.forward_hops,
                query == "has_within",
            ).distance
        return distance, self.ids[positions], plan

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
            anchor_mask, positions, int(hop_limits[-1]), direction, strategy, engine, "count_within"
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
                forward.indptr, forward.indices, anchor_mask, positions, hop_limits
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
        max_hops: int,
        direction: SearchDirection,
        engine: str | None = None,
    ) -> SearchResult:
        kernels = get_engine(engine or get_option("compute.engine"))
        adjacency = self._search_adjacency(direction)
        mask = self._mask(anchors)
        return kernels.multi_source_bfs(adjacency.indptr, adjacency.indices, mask, max_hops)

    def _adjacencies(self, direction: SearchDirection) -> tuple[sp.csr_array, sp.csr_array]:
        """Adjacency searched from the anchors, and from the candidates."""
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
        degree = np.diff(self._undirected_csr.indptr).astype(np.float64)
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
        # A self-loop is one undirected edge, not one in each direction.
        diagonal = np.arange(self.n_nodes)
        loops = sp.csr_array(
            (self.out_csr.diagonal(), (diagonal, diagonal)), shape=self.out_csr.shape
        )
        return (self.out_csr + self.in_csr - loops).tocsr()

    @cached_property
    def _undirected_csr(self) -> sp.csr_array:
        both = (self.out_csr + self.in_csr).tocsr()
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
