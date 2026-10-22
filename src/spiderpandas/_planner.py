"""Cost-based choice between searching from the anchors, the candidates, or both.

A reach query within ``k`` hops is answered by searching ``h`` hops backward
from the anchors, labeling every node reached with its exact distance, then
``k - h`` hops forward from each candidate toward those labels. ``h = k`` is
the search from the anchors, ``h = 0`` the per-candidate search, and anything
in between is bidirectional. The planner estimates the adjacency entries each
split reads and picks the cheapest; ``docs/theory.md`` derives the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

__all__ = ["Option", "QueryPlan", "plan_reach"]

STRATEGIES = ("auto", "anchors", "candidates", "bidirectional")


@dataclass(frozen=True)
class Option:
    """One way to answer the query and its estimated cost.

    Attributes
    ----------
    strategy : {"anchors", "candidates", "bidirectional"}
    backward_hops : int or None
        Depth of the search from the anchors; ``None`` means unlimited.
    forward_hops : int or None
        Depth of each search from a candidate; ``None`` means unlimited.
    estimated_entries : float
        Estimated adjacency entries read.
    """

    strategy: str
    backward_hops: int | None
    forward_hops: int | None
    estimated_entries: float


@dataclass(frozen=True)
class QueryPlan:
    """How a hop query will be answered, and why.

    Returned by :meth:`Graph.explain` and attached to query results as
    ``result.attrs["plan"]``.

    Attributes
    ----------
    max_hops : int or None
        Hop limit of the query; ``None`` means unlimited.
    direction : str
        Which paths count; see :meth:`Graph.distance_to`.
    engine : str
        Engine that runs the searches.
    n_nodes, n_anchors, n_candidates : int
        Graph size and the sizes of the two node sets.
    edge_share : float
        Share of adjacency entries pointing at an anchor: the chance that a
        search from a candidate meets an anchor at each entry it reads.
    mean_degree : float
        Mean number of neighbors per node in the searched adjacency.
    branching_factor : float
        Estimated frontier growth per hop.
    options : tuple of Option
        Every strategy considered, with its estimated cost.
    chosen : Option
        The option that will run.
    """

    max_hops: int | None
    direction: str
    engine: str
    n_nodes: int
    n_anchors: int
    n_candidates: int
    edge_share: float
    mean_degree: float
    branching_factor: float
    options: tuple[Option, ...]
    chosen: Option

    @property
    def strategy(self) -> str:
        """Name of the chosen strategy."""
        return self.chosen.strategy

    def costs(self) -> pd.DataFrame:
        """Return every option and its estimated cost as a DataFrame."""
        frame = pd.DataFrame(
            [
                {
                    "strategy": o.strategy,
                    "backward_hops": o.backward_hops,
                    "forward_hops": o.forward_hops,
                    "estimated_entries": o.estimated_entries,
                    "chosen": o == self.chosen,
                }
                for o in self.options
            ]
        )
        return frame.astype({"backward_hops": "Int64", "forward_hops": "Int64"})

    def __str__(self) -> str:
        hops = "unlimited hops" if self.max_hops is None else f"{self.max_hops} hops"
        lines = [
            f"QueryPlan: reach within {hops}, direction={self.direction!r}, engine={self.engine!r}",
            f"  anchors     {_nodes(self.n_anchors)}, edge share {self.edge_share:.2%}",
            f"  candidates  {_nodes(self.n_candidates)}",
            f"  graph       {_nodes(self.n_nodes)}, mean degree {self.mean_degree:.1f}, "
            f"branching factor {self.branching_factor:.1f}",
            "",
            f"  {'strategy':<14}{'backward':>9}{'forward':>9}{'est. entries':>16}",
        ]
        for o in self.options:
            back = "all" if o.backward_hops is None else str(o.backward_hops)
            fwd = "all" if o.forward_hops is None else str(o.forward_hops)
            marker = "  <- chosen" if o == self.chosen else ""
            lines.append(
                f"  {o.strategy:<14}{back:>9}{fwd:>9}{o.estimated_entries:>16,.0f}{marker}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


def _nodes(count: int) -> str:
    return f"{count:,} node" + ("" if count == 1 else "s")


def _growth(branching: float, hops: int) -> float:
    """Sum of branching**i for i < hops: total frontier size relative to the first."""
    return float(sum(branching**i for i in range(hops)))


def plan_reach(
    *,
    max_hops: int | None,
    direction: str,
    engine: str,
    n_nodes: int,
    n_entries: int,
    n_anchors: int,
    anchor_volume: int,
    n_candidates: int,
    candidate_volume: int,
    branching_factor: float,
    strategy: str = "auto",
    exact: bool = False,
) -> QueryPlan:
    """Estimate the cost of each way to answer a reach query and choose one.

    Parameters
    ----------
    max_hops : int or None
        Hop limit; ``None`` means unlimited.
    direction : str
        Recorded in the plan.
    engine : str
        Recorded in the plan.
    n_nodes : int
        Nodes in the graph.
    n_entries : int
        Adjacency entries in the searched adjacency (``m``).
    n_anchors, anchor_volume : int
        Number of anchors and their summed degree in the backward adjacency.
    n_candidates, candidate_volume : int
        Number of candidates and their summed degree in the forward adjacency.
    branching_factor : float
        Frontier growth per hop.
    strategy : {"auto", "anchors", "candidates", "bidirectional"}
        ``"auto"`` chooses the cheapest option; any other value restricts the
        choice to that strategy.
    exact : bool, default False
        Plan for exact distances rather than reach. A search from a candidate
        can then stop early only on an anchor itself, so bidirectional splits
        are not considered.

    Returns
    -------
    QueryPlan
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {list(STRATEGIES)}, got {strategy!r}")
    m = max(n_entries, 1)
    share = anchor_volume / m
    per_candidate_degree = candidate_volume / n_candidates if n_candidates else 0.0
    kappa = max(branching_factor, 1.0)

    def forward_cost(labeled_share: float, hops: int | None) -> float:
        # Each search reads about 1 / share entries before meeting a labeled
        # node, and never more than its own neighborhood (or the whole graph).
        reach = m if hops is None else min(m, per_candidate_degree * _growth(kappa, hops))
        per_search = min(reach, 1.0 / labeled_share) if labeled_share > 0 else reach
        return n_candidates * per_search

    options: list[Option] = []
    if max_hops is None:
        # Unlimited depth: the search from the anchors ends up reading every entry.
        options.append(Option("anchors", None, 0, float(m if n_anchors else 0)))
        options.append(Option("candidates", 0, None, forward_cost(share, None)))
    else:
        splits = (0, max_hops) if exact else range(max_hops + 1)
        for h in dict.fromkeys(splits):
            backward = min(m, anchor_volume * _growth(kappa, h)) if h else 0.0
            f = max_hops - h
            labeled = min(1.0, share * _growth(kappa, h + 1))
            forward = forward_cost(labeled, f) if f else 0.0
            name = "anchors" if h == max_hops else "candidates" if h == 0 else "bidirectional"
            options.append(Option(name, h, f, float(backward + forward)))

    eligible = [o for o in options if strategy in ("auto", o.strategy)]
    if not eligible:
        raise ValueError(
            f"strategy {strategy!r} applies to has_within with a hop limit of at least 2"
        )
    # Ties go to the deeper backward search, whose cost is bounded by m.
    chosen = min(eligible, key=lambda o: (o.estimated_entries, -(o.backward_hops or 0)))
    return QueryPlan(
        max_hops=max_hops,
        direction=direction,
        engine=engine,
        n_nodes=n_nodes,
        n_anchors=n_anchors,
        n_candidates=n_candidates,
        edge_share=share,
        mean_degree=n_entries / n_nodes if n_nodes else 0.0,
        branching_factor=branching_factor,
        options=tuple(options),
        chosen=chosen,
    )
