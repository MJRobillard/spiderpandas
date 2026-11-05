import dataclasses

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas._engines.numpy_engine import multi_source_bfs, neighbors
from strategies import GraphCase, directions, graph_cases, hops


def graph_from_case(case: GraphCase) -> spd.Graph:
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)


def as_oracle(distance: pd.Series) -> list[int]:
    return distance.fillna(oracle.UNREACHED).astype(int).tolist()


@pytest.fixture
def family():
    # Francis -> Reese -> Malcolm -> Dewey -> Jamie, plus Hal -> Lois and Lois -> Malcolm.
    edges = pd.DataFrame(
        {
            "src": ["Francis", "Reese", "Malcolm", "Dewey", "Hal", "Lois"],
            "dst": ["Reese", "Malcolm", "Dewey", "Jamie", "Lois", "Malcolm"],
        }
    )
    nodes = pd.DataFrame(
        {
            "id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie", "Hal", "Lois"],
            "in_trouble": [True, True, False, True, False, False, False],
        }
    )
    return spd.Graph.from_pandas(edges, nodes)


ENGINES = spd.available_engines()


@pytest.mark.parametrize("engine", ENGINES)
class TestAgainstOracle:
    @given(graph_cases(), hops, directions)
    def test_distance_to(self, engine, case, k, direction):
        g = graph_from_case(case)
        observed = g.distance_to("is_anchor", max_hops=k, direction=direction, engine=engine)
        expected = oracle.distance_to(case.n, case.edges, case.mask, k, direction)
        assert as_oracle(observed) == expected

    @given(graph_cases(), directions)
    def test_unlimited_distance(self, engine, case, direction):
        g = graph_from_case(case)
        observed = g.distance_to("is_anchor", direction=direction, engine=engine)
        expected = oracle.distance_to(case.n, case.edges, case.mask, case.n, direction)
        assert as_oracle(observed) == expected

    @given(graph_cases(), hops, directions)
    def test_has_within(self, engine, case, k, direction):
        g = graph_from_case(case)
        observed = g.has_within("is_anchor", k, direction=direction, engine=engine)
        expected = oracle.has_within(case.n, case.edges, case.mask, k, direction)
        assert observed.tolist() == expected

    @given(graph_cases(), st.sets(hops, min_size=1, max_size=3), directions)
    def test_features(self, engine, case, ks, direction):
        g = graph_from_case(case)
        frame = g.features({"a": "is_anchor"}, ks=ks, direction=direction, engine=engine)
        expected = oracle.distance_to(case.n, case.edges, case.mask, max(ks), direction)
        assert as_oracle(frame["a_distance"]) == expected
        for k in ks:
            reach = oracle.has_within(case.n, case.edges, case.mask, k, direction)
            assert frame[f"a_within_{k}"].tolist() == reach


class TestDistanceTo:
    def test_follows_out_edges_by_default(self, family):
        d = family.distance_to("in_trouble")
        assert d.fillna(-1).to_dict() == {
            "Francis": 0,
            "Reese": 0,
            "Malcolm": 1,
            "Dewey": 0,
            "Jamie": -1,  # nobody in trouble downstream of Jamie
            "Hal": 3,
            "Lois": 2,
        }

    def test_in_direction(self, family):
        d = family.distance_to("in_trouble", direction="in")
        assert d["Jamie"] == 1
        assert d["Malcolm"] == 1
        assert d["Hal"] is pd.NA

    def test_result_is_indexed_and_named(self, family):
        d = family.distance_to("in_trouble")
        assert d.index.equals(family.ids)
        assert d.name == "distance"
        assert str(d.dtype) == "Int64"

    def test_max_hops_truncates(self, family):
        assert family.distance_to("in_trouble", max_hops=2)["Hal"] is pd.NA

    def test_no_anchors(self, family):
        assert family.distance_to("in_trouble & ~in_trouble").isna().all()

    def test_accepts_every_selection_form(self, family):
        forms = [
            "in_trouble",
            spd.cls(in_trouble=True),
            family.nodes.in_trouble,
            family.nodes.in_trouble.to_numpy(),
            family.members("in_trouble"),
        ]
        results = [family.distance_to(f).tolist() for f in forms]
        assert all(r == results[0] for r in results)

    def test_candidate_ids_answer_in_the_given_order(self, family):
        everyone = family.has_within("in_trouble", 2)
        asked = pd.Index(family.ids[::-1][:3])
        within = family.has_within(family.members("in_trouble"), 2, candidates=asked)
        assert within.index.equals(asked)
        assert within.tolist() == everyone[asked].tolist()

    @pytest.mark.parametrize("bad", [-1, 1.5, True, "2"])
    def test_invalid_max_hops(self, family, bad):
        with pytest.raises(ValueError, match="max_hops"):
            family.distance_to("in_trouble", max_hops=bad)

    def test_invalid_direction(self, family):
        with pytest.raises(ValueError, match="direction"):
            family.distance_to("in_trouble", direction="sideways")


class TestHasWithin:
    def test_named_after_k(self, family):
        assert family.has_within("in_trouble", 2).name == "within_2"

    def test_zero_hops_is_membership(self, family):
        within = family.has_within("in_trouble", 0)
        assert within.tolist() == family.nodes.in_trouble.tolist()

    def test_invalid_k(self, family):
        with pytest.raises(ValueError, match="k must be"):
            family.has_within("in_trouble", -1)


class TestFeatures:
    def test_columns_for_each_anchor_set(self, family):
        frame = family.features({"trouble": "in_trouble", "lois": "index == 'Lois'"}, ks=[2, 1])
        assert list(frame.columns) == [
            "trouble_distance",
            "trouble_within_1",
            "trouble_within_2",
            "lois_distance",
            "lois_within_1",
            "lois_within_2",
        ]
        assert frame.index.equals(family.ids)
        assert frame.loc["Hal", "lois_distance"] == 1

    def test_distance_limited_to_largest_k(self, family):
        frame = family.features({"t": "in_trouble"}, ks=[2])
        assert frame.loc["Hal", "t_distance"] is pd.NA

    @pytest.mark.parametrize("ks", [[], [-1], [1, 2.5]])
    def test_invalid_ks(self, family, ks):
        with pytest.raises(ValueError, match="ks"):
            family.features({"t": "in_trouble"}, ks=ks)


class TestKernel:
    def test_neighbors_concatenates_rows(self):
        indptr = np.array([0, 2, 2, 5])
        indices = np.array([1, 2, 0, 1, 2])
        assert neighbors(indptr, indices, np.array([2, 0])).tolist() == [0, 1, 2, 1, 2]
        assert neighbors(indptr, indices, np.array([1])).tolist() == []

    def test_work_is_bounded_by_edges(self, family):
        adjacency = family.in_csr
        result = multi_source_bfs(
            adjacency.indptr, adjacency.indices, family.nodes.in_trouble.to_numpy()
        )
        assert result.edges_scanned <= adjacency.nnz
        assert result.layers >= result.distance.max()


STRATEGIES = ["auto", "anchors", "candidates", "bidirectional"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy", STRATEGIES)
class TestStrategiesAgainstOracle:
    @given(graph_cases(), st.integers(2, 4), directions, st.data())
    def test_distance_for_candidates(self, engine, strategy, case, k, direction, data):
        g = graph_from_case(case)
        chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
        kwargs = dict(candidates=np.array(chosen), direction=direction, engine=engine)
        if strategy == "bidirectional":
            with pytest.raises(ValueError, match="applies to has_within"):
                g.distance_to("is_anchor", max_hops=k, strategy=strategy, **kwargs)
            return
        observed = g.distance_to("is_anchor", max_hops=k, strategy=strategy, **kwargs)
        expected = oracle.distance_to(case.n, case.edges, case.mask, k, direction)
        assert observed.index.tolist() == [v for v in range(case.n) if chosen[v]]
        assert as_oracle(observed) == [expected[v] for v in range(case.n) if chosen[v]]

    @given(graph_cases(), st.integers(2, 4), directions, st.data())
    def test_has_within_for_candidates(self, engine, strategy, case, k, direction, data):
        g = graph_from_case(case)
        chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
        observed = g.has_within(
            "is_anchor",
            k,
            candidates=np.array(chosen),
            direction=direction,
            strategy=strategy,
            engine=engine,
        )
        expected = oracle.has_within(case.n, case.edges, case.mask, k, direction)
        assert observed.tolist() == [expected[v] for v in range(case.n) if chosen[v]]

    @given(graph_cases(), st.integers(2, 4), directions)
    def test_has_within_every_node(self, engine, strategy, case, k, direction):
        g = graph_from_case(case)
        observed = g.has_within(
            "is_anchor", k, direction=direction, strategy=strategy, engine=engine
        )
        assert observed.tolist() == oracle.has_within(case.n, case.edges, case.mask, k, direction)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy", ["auto", "anchors", "candidates"])
@given(case=graph_cases(), direction=directions)
def test_unlimited_distance_every_strategy(engine, strategy, case, direction):
    g = graph_from_case(case)
    observed = g.distance_to("is_anchor", direction=direction, strategy=strategy, engine=engine)
    assert as_oracle(observed) == oracle.distance_to(
        case.n, case.edges, case.mask, case.n, direction
    )


class TestPlans:
    def test_plan_attached_to_results(self, family):
        result = family.has_within("in_trouble", 2)
        assert isinstance(result.attrs["plan"], spd.QueryPlan)
        assert family.distance_to("in_trouble").attrs["plan"].max_hops is None

    def test_forced_strategy_is_recorded(self, family):
        plan = family.has_within("in_trouble", 3, strategy="bidirectional").attrs["plan"]
        assert plan.strategy == "bidirectional"
        assert 0 < plan.chosen.backward_hops < 3

    def test_explain_matches_query(self, family):
        plan = family.explain("in_trouble", 2, candidates="index == 'Hal'")
        result = family.has_within("in_trouble", 2, candidates="index == 'Hal'")
        # Results also record what ran, such as the search from the anchors.
        assert result.attrs["plan"].anchor_search is not None
        assert dataclasses.replace(result.attrs["plan"], anchor_search=None) == plan
        assert result.index.tolist() == ["Hal"]

    def test_explain_prints_options(self, family):
        plan = family.explain("in_trouble", 2)
        text = str(plan)
        assert repr(plan) == text
        assert "<- chosen" in text
        assert text.count("\n") >= 7

    def test_costs_frame(self, family):
        costs = family.explain("in_trouble", 3).costs()
        assert list(costs.columns) == [
            "strategy",
            "backward_hops",
            "forward_hops",
            "estimated_entries",
            "chosen",
        ]
        assert costs["chosen"].sum() == 1
        assert costs["backward_hops"].tolist() == [0, 1, 2, 3]

    def test_unlimited_plan_has_two_options(self, family):
        costs = family.explain("in_trouble").costs()
        assert costs["strategy"].tolist() == ["anchors", "candidates"]
        assert costs["backward_hops"].isna().tolist() == [True, False]

    @pytest.mark.parametrize(("k", "query"), [(1, None), (None, None), (3, "distance_to")])
    def test_bidirectional_only_for_reach_with_two_hops(self, family, k, query):
        with pytest.raises(ValueError, match="applies to has_within"):
            family.explain("in_trouble", k, query=query, strategy="bidirectional")

    def test_distance_plans_consider_pure_strategies(self, family):
        costs = family.explain("in_trouble", 3, query="distance_to").costs()
        assert costs["strategy"].tolist() == ["candidates", "anchors"]

    @pytest.mark.parametrize(
        ("k", "query", "match"),
        [(None, "has_within", "needs a hop limit"), (2, "count", "query must be")],
    )
    def test_explain_query_errors(self, family, k, query, match):
        with pytest.raises(ValueError, match=match):
            family.explain("in_trouble", k, query=query)

    def test_unknown_strategy(self, family):
        with pytest.raises(ValueError, match="strategy must be one of"):
            family.has_within("in_trouble", 2, strategy="sideways")

    def test_empty_candidates(self, family):
        result = family.distance_to("in_trouble", candidates="index == 'Otto'")
        assert result.empty

    def test_both_direction_branching_factor(self, family):
        assert family.explain("in_trouble", 2, direction="both").branching_factor > 0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("strategy", ["auto", "anchors", "candidates"])
@given(case=graph_cases(), k=hops, direction=directions, data=st.data())
def test_count_within_matches_oracle(engine, strategy, case, k, direction, data):
    g = graph_from_case(case)
    chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
    observed = g.count_within(
        "is_anchor",
        k,
        candidates=np.array(chosen),
        direction=direction,
        strategy=strategy,
        engine=engine,
    )
    expected = oracle.count_distinct_within(case.n, case.edges, case.mask, k, direction)
    assert observed.tolist() == [expected[v] for v in range(case.n) if chosen[v]]
    assert observed.attrs["plan"].query == "count_within"


@given(case=graph_cases(max_nodes=10, max_edges=20), k=st.integers(0, 3), direction=directions)
def test_count_walks_matches_oracle(case, k, direction):
    g = graph_from_case(case)
    observed = g.count_walks("is_anchor", k, direction=direction)
    assert observed.dtype == np.int64
    assert observed.tolist() == oracle.count_walks(case.n, case.edges, case.mask, k, direction)


@pytest.mark.parametrize("engine", ENGINES)
@given(case=graph_cases(), ks=st.sets(hops, min_size=1, max_size=3), direction=directions)
def test_feature_counts_match_oracle(engine, case, ks, direction):
    g = graph_from_case(case)
    frame = g.features({"a": "is_anchor"}, ks=ks, counts=True, direction=direction, engine=engine)
    for k in ks:
        expected = oracle.count_distinct_within(case.n, case.edges, case.mask, k, direction)
        assert frame[f"a_count_{k}"].tolist() == expected


class TestCounts:
    def test_count_series_shape(self, family):
        result = family.count_within("in_trouble", 2, candidates="index != 'Jamie'")
        assert result.name == "count_within_2"
        assert "Jamie" not in result.index
        assert result.dtype == np.int64

    def test_counts_reject_bidirectional(self, family):
        with pytest.raises(ValueError, match="applies to has_within"):
            family.count_within("in_trouble", 3, strategy="bidirectional")

    def test_count_plan_options(self, family):
        costs = family.explain("in_trouble", 2, query="count_within").costs()
        assert costs["strategy"].tolist() == ["candidates", "anchors"]
        assert "count_within(k=2)" in str(family.explain("in_trouble", 2, query="count_within"))

    def test_count_needs_k_in_explain(self, family):
        with pytest.raises(ValueError, match="count_within needs a hop limit"):
            family.explain("in_trouble", query="count_within")

    def test_walks_are_named_and_restricted(self, family):
        result = family.count_walks("in_trouble", 1, candidates="index == 'Hal'")
        assert result.name == "walks_1"
        assert result.index.tolist() == ["Hal"]

    def test_walks_reject_bad_direction(self, family):
        with pytest.raises(ValueError, match="direction"):
            family.count_walks("in_trouble", 1, direction="sideways")

    def test_walks_reject_negative_k(self, family):
        with pytest.raises(ValueError, match="k must be"):
            family.count_walks("in_trouble", -1)

    def test_feature_columns_with_counts(self, family):
        frame = family.features({"t": "in_trouble"}, ks=[1, 2], counts=True)
        assert list(frame.columns) == [
            "t_distance",
            "t_within_1",
            "t_within_2",
            "t_count_1",
            "t_count_2",
        ]
