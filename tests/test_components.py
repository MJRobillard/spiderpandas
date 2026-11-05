import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from test_adaptive import two_regions

import spiderpandas as spd
from spiderpandas._engines import get_engine
from spiderpandas._planner import plan_query
from strategies import graph_cases

ENGINES = spd.available_engines()
GRAPH = dict(n_nodes=1_000_000, n_entries=10_000_000, branching_factor=9.7)


def plan(region=None, n_candidates=1_000, k=3):
    return plan_query(
        query="has_within",
        max_hops=k,
        direction="out",
        engine="numpy",
        n_anchors=10_000,
        anchor_volume=100_000,
        n_candidates=n_candidates,
        candidate_volume=10 * n_candidates,
        anchor_region_entries=region,
        **GRAPH,
    )


class TestPlannerRegion:
    def test_search_from_the_anchors_is_capped_by_their_region(self):
        anchors = next(o for o in plan(region=50_000).options if o.strategy == "anchors")
        assert anchors.estimated_entries <= 50_000

    def test_small_region_favors_the_anchors(self):
        assert plan().chosen.backward_hops < 3
        assert plan(region=50_000).strategy == "anchors"

    def test_no_region_means_the_whole_graph(self):
        assert plan(region=None).options == plan(region=GRAPH["n_entries"]).options

    def test_region_share_is_recorded(self):
        assert plan(region=2_500_000).anchor_region_share == pytest.approx(0.25)
        assert plan().anchor_region_share == 1.0


@pytest.mark.parametrize("engine", ENGINES)
class TestComponents:
    def test_candidates_without_anchors_in_reach_need_no_search(self, engine):
        g, candidates = two_regions(bridge=False)
        result = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        plan = result.attrs["plan"]
        assert plan.n_isolated == candidates.sum()
        assert not plan.replans
        assert not result.any()
        assert len(result) == candidates.sum()

    def test_distances_of_isolated_candidates_are_missing(self, engine):
        g, candidates = two_regions(bridge=False)
        result = g.distance_to("is_anchor", candidates=candidates, engine=engine)
        assert result.isna().all()

    def test_anchor_region_is_the_anchored_component(self, engine):
        g, candidates = two_regions(bridge=False)
        plan = g.explain("is_anchor", 3, engine=engine)
        anchored_entries = int(np.diff(g.in_csr.indptr)[:1_000].sum())
        assert plan.anchor_region_share == pytest.approx(anchored_entries / g.in_csr.nnz)
        assert plan.strategy == "anchors"

    def test_mixed_candidates_match_the_static_plan(self, engine):
        g, candidates = two_regions(bridge=False)
        candidates = candidates.copy()
        candidates[:1_000:7] = True  # some candidates in the anchored component
        result = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        assert result.attrs["plan"].n_isolated == candidates[1_000:].sum()
        for strategy in ("anchors", "candidates", "bidirectional"):
            other = g.has_within(
                "is_anchor", 3, candidates=candidates, strategy=strategy, engine=engine
            )
            pd.testing.assert_series_equal(result, other)
        assert result.iloc[: len(range(0, 1_000, 7))].any()

    def test_a_bridge_joins_the_components(self, engine):
        g, candidates = two_regions()
        plan = g.explain("is_anchor", 3, candidates=candidates, engine=engine)
        assert plan.anchor_region_share == 1.0
        result = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        assert result.attrs["plan"].n_isolated == 0

    def test_isolated_candidates_are_printed(self, engine):
        g, candidates = two_regions(bridge=False)
        text = str(g.has_within("is_anchor", 3, candidates=candidates, engine=engine).attrs["plan"])
        assert "without anchors" in text


@pytest.mark.parametrize("engine", ENGINES)
@given(case=graph_cases())
def test_weak_components_match_networkx(engine, case):
    g = spd.Graph.from_pandas(
        pd.DataFrame(case.edges, columns=["src", "dst"]),
        pd.DataFrame({"id": range(case.n)}),
    )
    labels = get_engine(engine).weak_components(g.out_csr.indptr, g.out_csr.indices)
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(range(case.n))
    nx_graph.add_edges_from(case.edges)
    expected = {frozenset(c) for c in nx.connected_components(nx_graph)}
    observed = {}
    for position, label in enumerate(labels.tolist()):
        observed.setdefault(label, set()).add(int(g.ids[position]))
    assert {frozenset(c) for c in observed.values()} == expected
    assert sorted(set(labels.tolist())) == list(range(len(expected)))
