"""Anchor sets prepared once for many hop queries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd

from spiderpandas._config import get_option
from spiderpandas._engines import get_engine
from spiderpandas._engines.base import UNREACHED, Workspace
from spiderpandas._planner import plan_query

if TYPE_CHECKING:
    from spiderpandas.graph import Graph, SearchDirection, Selection

__all__ = ["PreparedAnchors"]


class PreparedAnchors:
    """An anchor set ready for repeated :meth:`has_within` queries.

    Returned by :meth:`Graph.prepare_anchors`. What a query needs to know about
    the anchors is worked out once: their positions, the components that hold
    them, their summed degree, and their labels in a search workspace of their
    own, out to the deepest search from the anchors any query has needed so
    far. A query then costs the lookup of its candidates and the searches from
    them, however many anchors there are.

    The workspace holds two arrays of graph size for as long as the object
    lives. Queries on one object must not run concurrently.

    Attributes
    ----------
    graph : Graph
        The graph the anchors belong to.
    direction : {"out", "in", "both"}
        Which paths count; see :meth:`Graph.distance_to`.
    n_anchors : int
        Number of anchors.
    """

    def __init__(self, graph: Graph, anchors: Selection, direction: SearchDirection) -> None:
        self.graph = graph
        self.direction = direction
        self._positions = graph._positions(anchors)
        self.n_anchors = len(self._positions)
        self._anchored = graph._anchored_components(self._positions)
        back_degree, _ = graph._search_degrees(direction)
        self._anchor_volume = int(back_degree[self._positions].sum())
        self._region_entries = int(graph._component_entries(direction)[self._anchored].sum())
        self._workspace = Workspace(graph.n_nodes)
        self._labels: npt.NDArray[np.int64] | None = None
        self._depth = -1  # every node this many hops from an anchor is labeled

    def _labels_to(self, depth: int, engine: str) -> npt.NDArray[np.int64]:
        """Labels exact out to at least `depth` hops, searching deeper only when needed."""
        if self._labels is None or depth > self._depth:
            backward, _ = self.graph._adjacencies(self.direction)
            self._labels = (
                get_engine(engine)
                .multi_source_bfs(
                    backward.indptr, backward.indices, self._positions, depth, self._workspace
                )
                .distance
            )
            self._depth = depth
        return self._labels

    def has_within(
        self,
        k: int,
        *,
        candidates: Selection | None = None,
        strategy: str = "auto",
        engine: str | None = None,
    ) -> pd.Series:
        """Return whether an anchor lies within `k` hops of each candidate.

        Answers as :meth:`Graph.has_within` does, with the plan used in
        ``attrs["plan"]``. The planned strategy runs without the budgeted
        search from the anchors, whose labels are already in place; labels
        that earlier queries searched deeper shorten the searches from the
        candidates.

        Parameters
        ----------
        k : int
            Largest number of hops allowed.
        candidates : str, ClassSpec, Index, boolean Series or boolean array-like, optional
            Only answer for these nodes; see :meth:`Graph.members`. ``None``
            answers for every node.
        strategy : {"auto", "anchors", "candidates", "bidirectional"}, default "auto"
            How to search; see :meth:`Graph.explain`.
        engine : {"auto", "numpy", "numba"}, optional
            Engine that runs the search. Defaults to the ``compute.engine``
            option.

        Returns
        -------
        Series
            Booleans indexed by candidate id, named ``"within_{k}"``.
        """
        from spiderpandas.graph import _check_hops

        _check_hops(k, "k")
        g = self.graph
        positions = g._candidate_positions(candidates)
        live = slice(None) if self._anchored.all() else self._anchored[g._components[positions]]
        searched = positions[live]
        backward, forward = g._adjacencies(self.direction)
        _, fwd_degree = g._search_degrees(self.direction)
        plan = plan_query(
            query="has_within",
            max_hops=k,
            direction=self.direction,
            engine=get_engine(engine or get_option("compute.engine")).name,
            strategy=strategy,
            n_nodes=g.n_nodes,
            n_entries=int(backward.nnz),
            n_anchors=self.n_anchors,
            anchor_volume=self._anchor_volume,
            n_candidates=len(searched),
            candidate_volume=int(fwd_degree[searched].sum()),
            branching_factor=g._branching_factor(self.direction),
            anchor_region_entries=self._region_entries,
            n_isolated=len(positions) - len(searched),
        )
        reached = np.zeros(len(positions), dtype=bool)
        if len(searched):
            depth = plan.chosen.backward_hops
            labels = self._labels_to(k if depth is None else depth, plan.engine)
            # Labels exact to depth d settle every candidate within k after k - d forward hops.
            forward_hops = k - min(self._depth, k)
            if forward_hops == 0:
                found = labels[searched]
                reached[live] = (found != UNREACHED) & (found <= k)
            else:
                reached[live] = (
                    get_engine(plan.engine)
                    .per_candidate_bfs(
                        forward.indptr,
                        forward.indices,
                        labels,
                        searched,
                        k,
                        forward_hops,
                        True,
                        self._workspace,
                    )
                    .distance
                    != UNREACHED
                )
        result = pd.Series(reached, index=g.ids[positions], name=f"within_{k}")
        result.attrs["plan"] = plan
        return result
