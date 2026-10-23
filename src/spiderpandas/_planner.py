"""Cost-based choice between searching from the anchors, the candidates, or both.

A reach query within ``k`` hops is answered by searching ``h`` hops backward
from the anchors, labeling every node reached with its exact distance, then
``k - h`` hops forward from each candidate toward those labels. ``h = k`` is
the search from the anchors, ``h = 0`` the per-candidate search, and anything
in between is bidirectional. Distinct counts cannot stop early or share
labels, so they choose between one search per anchor and one per candidate.
The planner estimates the adjacency entries each option reads and picks the
cheapest; ``docs/theory.md`` derives the model. While the candidates are
searched, :mod:`spiderpandas._sequential` checks the plan's hit rate against
what the searches observe and replans when they hit too rarely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

__all__ = ["AnchorSearch", "Option", "QueryPlan", "Replan", "plan_query"]

STRATEGIES = ("auto", "anchors", "candidates", "bidirectional")
QUERIES = ("has_within", "distance_to", "count_within")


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
    hit_rate : float or None
        Estimated chance that an entry read by a search from a candidate
        points at a labeled node; ``None`` when there is no such search.
    """

    strategy: str
    backward_hops: int | None
    forward_hops: int | None
    estimated_entries: float
    hit_rate: float | None = None


@dataclass(frozen=True)
class Replan:
    """A decision, taken while the candidates were searched, to reconsider the plan.

    Attributes
    ----------
    after : int
        Candidates already answered.
    trigger : {"sequential test", "budget"}
        ``"sequential test"`` when the hits observed so far favored a lower
        hit rate than planned; ``"budget"`` when the entries read reached the
        estimated cost of the cheapest deeper split.
    expected_rate, observed_rate : float
        Hit rate per entry read, as planned and as observed.
    chosen : Option
        The option used for the remaining candidates; the previous one when
        switching did not pay.
    """

    after: int
    trigger: str
    expected_rate: float
    observed_rate: float
    chosen: Option


@dataclass(frozen=True)
class AnchorSearch:
    """The search from the anchors run first, within the chosen plan's estimated cost.

    The cost model can overestimate the search from the anchors, most where
    neighborhoods grow slowly, as in a near-planar grid, or where the anchors
    sit in a small region. Running that search first, but stopping it once
    it has read as many entries as the chosen plan is expected to, measures
    it instead: if it finishes, it is the answer; if not, its labels are
    exact up to the layers it completed, which is a split as deep as those.

    Attributes
    ----------
    budget : int
        Entries the search could read: the chosen plan's estimated cost.
    entries_read : int
        Entries it read.
    depth : int
        Layers it completed.
    finished : bool
        Whether it reached the hop limit, or ran out of nodes, within budget.
    chosen : Option
        How the query was answered after it: the search from the anchors
        when it finished, a split at `depth` when that is at least as deep
        as the planned one, otherwise the planned option.
    """

    budget: int
    entries_read: int
    depth: int
    finished: bool
    chosen: Option


@dataclass(frozen=True)
class QueryPlan:
    """How a hop query will be answered, and why.

    Returned by :meth:`Graph.explain` and attached to query results as
    ``result.attrs["plan"]``.

    Attributes
    ----------
    query : {"has_within", "distance_to", "count_within"}
        The query planned.
    max_hops : int or None
        Hop limit of the query; ``None`` means unlimited.
    direction : str
        Which paths count; see :meth:`Graph.distance_to`.
    engine : str
        Engine that runs the searches.
    n_nodes, n_anchors, n_candidates : int
        Graph size, number of anchors, and number of candidates searched.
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
    replans : tuple of Replan
        Replans taken while the query ran, on results only; see
        :attr:`final`.
    anchor_region_share : float
        Share of adjacency entries in the connected components that hold an
        anchor. No search leaves its component, so every search from the
        anchors stays within this region.
    n_isolated : int
        Candidates in components without anchors, answered without a search
        and not counted in `n_candidates`.
    anchor_search : AnchorSearch or None
        The budgeted search from the anchors, on results of queries planned
        with ``strategy="auto"`` whose plan was not the search from the
        anchors.
    """

    query: str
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
    replans: tuple[Replan, ...] = field(default=())
    anchor_region_share: float = 1.0
    n_isolated: int = 0
    anchor_search: AnchorSearch | None = None

    @property
    def strategy(self) -> str:
        """Name of the chosen strategy."""
        return self.chosen.strategy

    @property
    def final(self) -> Option:
        """The option that answered the last candidates."""
        if self.replans:
            return self.replans[-1].chosen
        if self.anchor_search is not None:
            return self.anchor_search.chosen
        return self.chosen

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
        limit = "max_hops" if self.query == "distance_to" else "k"
        lines = [
            f"QueryPlan for {self.query}({limit}={self.max_hops}), "
            f"direction={self.direction!r}, engine={self.engine!r}",
            f"  anchors     {_nodes(self.n_anchors)}, edge share {self.edge_share:.2%}"
            + (
                f", in components holding {self.anchor_region_share:.2%} of entries"
                if self.anchor_region_share < 1
                else ""
            ),
            f"  candidates  {_nodes(self.n_candidates)}"
            + (
                f", plus {self.n_isolated:,} in components without anchors, "
                "answered without a search"
                if self.n_isolated
                else ""
            ),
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
        if self.anchor_search is not None:
            a = self.anchor_search
            outcome = (
                f"finished after {a.entries_read:,} entries"
                if a.finished
                else f"stopped after {a.depth} hops and {a.entries_read:,} entries"
            )
            back = "all" if a.chosen.backward_hops is None else str(a.chosen.backward_hops)
            lines += [
                "",
                f"  searched from the anchors first, within {a.budget:,} entries: {outcome}; "
                f"answered with {a.chosen.strategy}, backward {back}",
            ]
        if self.replans:
            lines.append("")
        for r in self.replans:
            back = "all" if r.chosen.backward_hops is None else str(r.chosen.backward_hops)
            lines.append(
                f"  replanned after {_nodes(r.after)} ({r.trigger}): hit rate "
                f"{r.observed_rate:.2%} against {r.expected_rate:.2%} planned; "
                f"continued with {r.chosen.strategy}, backward {back}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return str(self)


def _nodes(count: int) -> str:
    return f"{count:,} node" + ("" if count == 1 else "s")


def _growth(branching: float, hops: int) -> float:
    """Sum of branching**i for i < hops: total frontier size relative to the first."""
    return float(sum(branching**i for i in range(hops)))


def plan_query(
    *,
    query: str,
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
    hit_rate_scale: float = 1.0,
    anchor_region_entries: int | None = None,
    n_isolated: int = 0,
) -> QueryPlan:
    """Estimate the cost of each way to answer a query and choose one.

    Parameters
    ----------
    query : {"has_within", "distance_to", "count_within"}
        Reach queries consider every split of the hop budget. Exact distances
        can stop a candidate's search early only on an anchor itself, so they
        consider the two pure strategies. Distinct counts consider one search
        per anchor against one per candidate.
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
    hit_rate_scale : float, default 1.0
        Factor applied to every estimated hit rate. Replanning passes the
        hit rate observed so far divided by the planned one.
    anchor_region_entries : int, optional
        Adjacency entries in the connected components that hold an anchor.
        Searches from the anchors stay within them, and so do reach searches
        from candidates, which callers restrict to those components. ``None``
        means the whole graph.
    n_isolated : int, default 0
        Candidates left out because no anchor shares their component;
        recorded in the plan.

    Returns
    -------
    QueryPlan
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {list(STRATEGIES)}, got {strategy!r}")
    if query not in QUERIES:
        raise ValueError(f"query must be one of {list(QUERIES)}, got {query!r}")
    m = max(n_entries, 1)
    region = m if anchor_region_entries is None else max(0, min(anchor_region_entries, m))
    share = anchor_volume / m * hit_rate_scale
    per_candidate_degree = candidate_volume / n_candidates if n_candidates else 0.0
    kappa = max(branching_factor, 1.0)

    def forward_cost(labeled_share: float, hops: int | None) -> float:
        # Each search reads about 1 / share entries before meeting a labeled
        # node, and never more than its own neighborhood (or the anchors' region).
        reach = region if hops is None else min(region, per_candidate_degree * _growth(kappa, hops))
        per_search = min(reach, 1.0 / labeled_share) if labeled_share > 0 else reach
        return n_candidates * per_search

    options: list[Option] = []
    if query == "count_within":
        if max_hops is None:
            raise ValueError("count_within needs a hop limit k")
        # Counting cannot stop early: every search explores its whole
        # k-neighborhood, which is never more than the whole graph.
        growth = _growth(kappa, max_hops)
        from_anchors = min(n_anchors * region, anchor_volume * growth)
        from_candidates = min(n_candidates * m, candidate_volume * growth)
        options.append(Option("candidates", 0, max_hops, float(from_candidates)))
        options.append(Option("anchors", max_hops, 0, float(from_anchors)))
    elif max_hops is None:
        # Unlimited depth: the search from the anchors reads every entry of its region.
        options.append(Option("anchors", None, 0, float(region if n_anchors else 0)))
        options.append(Option("candidates", 0, None, forward_cost(share, None), min(1.0, share)))
    else:
        splits = (0, max_hops) if query == "distance_to" else range(max_hops + 1)
        for h in dict.fromkeys(splits):
            backward = min(region, anchor_volume * _growth(kappa, h)) if h else 0.0
            f = max_hops - h
            labeled = min(1.0, share * _growth(kappa, h + 1))
            forward = forward_cost(labeled, f) if f else 0.0
            name = "anchors" if h == max_hops else "candidates" if h == 0 else "bidirectional"
            options.append(Option(name, h, f, float(backward + forward), labeled if f else None))

    eligible = [o for o in options if strategy in ("auto", o.strategy)]
    if not eligible:
        raise ValueError(
            f"strategy {strategy!r} applies to has_within with a hop limit of at least 2"
        )
    # Ties go to the deeper backward search, whose cost is bounded by m.
    chosen = min(eligible, key=lambda o: (o.estimated_entries, -(o.backward_hops or 0)))
    return QueryPlan(
        query=query,
        max_hops=max_hops,
        direction=direction,
        engine=engine,
        n_nodes=n_nodes,
        n_anchors=n_anchors,
        n_candidates=n_candidates,
        edge_share=anchor_volume / m,
        mean_degree=n_entries / n_nodes if n_nodes else 0.0,
        branching_factor=branching_factor,
        options=tuple(options),
        chosen=chosen,
        anchor_region_share=region / m,
        n_isolated=n_isolated,
    )
