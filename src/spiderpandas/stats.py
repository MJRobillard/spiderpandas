"""Load-time graph and class statistics.

These are the inputs to the query planner. Every quantity here is computed in a
single vectorized pass, in O(n * c + m) time for n nodes, c attribute columns
and m edges. See ``docs/theory.md`` for how each one enters the cost model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api import types as ptypes

__all__ = ["GraphStats", "compute_stats"]

CLASS_STAT_COLUMNS = ["count", "prevalence", "vol_out", "vol_in"]


@dataclass(frozen=True)
class GraphStats:
    """Summary statistics of a :class:`Graph`, computed once at load.

    Degrees count distinct neighbors, because that is what a breadth-first
    search scans; parallel edges are reflected only in `n_edges`.

    Attributes
    ----------
    n_nodes : int
        Number of nodes, n.
    n_edges : int
        Number of edges, counting parallel edges.
    n_adjacent_pairs : int
        Number of distinct ordered pairs ``(u, v)`` joined by an edge.
    mean_degree : float
        Mean out-degree, which equals the mean in-degree.
    mean_in_out_degree : float
        Mean over nodes of ``in_degree * out_degree``.
    branching_factor : float
        Expected frontier growth per hop under the directed configuration
        model, ``mean_in_out_degree / mean_degree``. It is the same for
        forward and backward search.
    max_out_degree, max_in_degree : int
        Largest out- and in-degree.
    classes : DataFrame
        One row per ``(column, value)`` for every low-cardinality attribute
        column, with columns ``count``, ``prevalence``, ``vol_out`` and
        ``vol_in``. ``vol_*`` is the summed degree of the class: the exact
        number of edges scanned by the first hop of a search from it.
    """

    n_nodes: int
    n_edges: int
    n_adjacent_pairs: int
    mean_degree: float
    mean_in_out_degree: float
    branching_factor: float
    max_out_degree: int
    max_in_degree: int
    classes: pd.DataFrame

    def summary(self) -> pd.Series:
        """Return the graph-level statistics as a Series.

        Returns
        -------
        Series
            Indexed by statistic name.
        """
        fields = [
            "n_nodes",
            "n_edges",
            "n_adjacent_pairs",
            "mean_degree",
            "mean_in_out_degree",
            "branching_factor",
            "max_out_degree",
            "max_in_degree",
        ]
        return pd.Series({f: getattr(self, f) for f in fields}, name="graph", dtype=object)


def compute_stats(
    nodes: pd.DataFrame,
    out_degree: npt.NDArray[np.integer],
    in_degree: npt.NDArray[np.integer],
    *,
    n_edges: int,
    max_categories: int = 64,
) -> GraphStats:
    """Compute :class:`GraphStats` from node attributes and degree arrays.

    Parameters
    ----------
    nodes : DataFrame
        Node attribute table, rows in internal id order.
    out_degree, in_degree : numpy.ndarray of int
        Distinct-neighbor degrees in internal id order.
    n_edges : int
        Edge count including parallel edges.
    max_categories : int, default 64
        Columns with more distinct values than this are not profiled.

    Returns
    -------
    GraphStats
    """
    n = len(nodes)
    n_pairs = int(out_degree.sum())
    mean_degree = n_pairs / n if n else 0.0
    product = in_degree.astype(np.float64) @ out_degree.astype(np.float64)
    mean_in_out = float(product) / n if n else 0.0
    return GraphStats(
        n_nodes=n,
        n_edges=n_edges,
        n_adjacent_pairs=n_pairs,
        mean_degree=mean_degree,
        mean_in_out_degree=mean_in_out,
        branching_factor=mean_in_out / mean_degree if mean_degree else 0.0,
        max_out_degree=int(out_degree.max(initial=0)),
        max_in_degree=int(in_degree.max(initial=0)),
        classes=_class_table(nodes, out_degree, in_degree, max_categories),
    )


def _is_profiled(col: pd.Series) -> bool:
    if ptypes.is_float_dtype(col.dtype) or ptypes.is_complex_dtype(col.dtype):
        return False
    return (
        ptypes.is_bool_dtype(col.dtype)
        or isinstance(col.dtype, pd.CategoricalDtype)
        or ptypes.is_integer_dtype(col.dtype)
        or ptypes.is_string_dtype(col.dtype)
        or ptypes.is_object_dtype(col.dtype)
    )


def _class_table(
    nodes: pd.DataFrame,
    out_degree: npt.NDArray[np.integer],
    in_degree: npt.NDArray[np.integer],
    max_categories: int,
) -> pd.DataFrame:
    n = len(nodes)
    keys: list[tuple[str, object]] = []
    blocks: list[npt.NDArray[np.float64]] = []
    for name in nodes.columns:
        col = nodes[name]
        if not _is_profiled(col):
            continue
        codes, uniques = pd.factorize(col, use_na_sentinel=True)
        k = len(uniques)
        if k == 0 or k > max_categories:
            continue
        valid = codes >= 0
        c = codes[valid]
        count = np.bincount(c, minlength=k)
        vol_out = np.bincount(c, weights=out_degree[valid], minlength=k)
        vol_in = np.bincount(c, weights=in_degree[valid], minlength=k)
        order = np.argsort(-count, kind="stable")  # like value_counts: most frequent first
        keys.extend((str(name), uniques[int(i)]) for i in order)
        blocks.append(np.column_stack([count, count / n, vol_out, vol_in])[order])

    index = pd.MultiIndex.from_tuples(keys, names=["column", "value"]) if keys else None
    data = np.vstack(blocks) if blocks else np.empty((0, 4))
    table = pd.DataFrame(data, index=index, columns=CLASS_STAT_COLUMNS)
    return table.astype({"count": np.int64, "vol_out": np.int64, "vol_in": np.int64})
