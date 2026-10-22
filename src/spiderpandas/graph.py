"""The :class:`Graph` container."""

from __future__ import annotations

from collections.abc import Hashable
from functools import cached_property
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

from spiderpandas.classes import ClassSpec
from spiderpandas.stats import GraphStats, compute_stats

__all__ = ["Graph"]

Direction = Literal["out", "in"]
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
