import math
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas import _sequential
from spiderpandas._planner import plan_query
from spiderpandas._sequential import ConditionalTest, PooledTest
from strategies import GraphCase, directions, graph_cases

ENGINES = spd.available_engines()


@pytest.fixture(autouse=True)
def adaptive():
    """Replanning is off by default; every test here is about it."""
    with spd.option_context("planner.adaptive", True):
        yield


class TestPooledTest:
    def test_wald_thresholds(self):
        test = PooledTest(expected=0.1, switch=0.01, alpha=0.05, beta=0.2)
        assert test.upper == pytest.approx(math.log(0.8 / 0.05))
        assert test.lower == pytest.approx(math.log(0.2 / 0.95))

    def test_log_likelihood_ratio(self):
        test = PooledTest(expected=0.1, switch=0.01)
        test.update(hits=1, entries=20)
        expected = math.log(0.01 / 0.1) + 19 * math.log(0.99 / 0.9)
        assert test.log_likelihood_ratio == pytest.approx(expected)

    def test_updates_accumulate(self):
        once = PooledTest(expected=0.1, switch=0.01)
        once.update(hits=2, entries=30)
        twice = PooledTest(expected=0.1, switch=0.01)
        twice.update(hits=1, entries=10)
        twice.update(hits=1, entries=20)
        assert twice.log_likelihood_ratio == pytest.approx(once.log_likelihood_ratio)

    def test_misses_at_the_switch_rate_decide_switch(self):
        test = PooledTest(expected=0.1, switch=0.01)
        assert test.update(hits=0, entries=100) == "switch"

    def test_hits_at_the_expected_rate_decide_stay(self):
        test = PooledTest(expected=0.1, switch=0.01)
        assert test.update(hits=10, entries=100) == "stay"

    def test_too_little_evidence_decides_nothing(self):
        test = PooledTest(expected=0.1, switch=0.01)
        assert test.update(hits=0, entries=5) is None

    @pytest.mark.parametrize(
        ("expected", "switch"), [(0.1, 0.1), (0.1, 0.2), (0.0, 0.0), (1.0, 0.5), (0.1, 0.0)]
    )
    def test_rejects_rates_that_cannot_be_tested(self, expected, switch):
        with pytest.raises(ValueError, match="rates"):
            PooledTest(expected=expected, switch=switch)


class TestConditionalTest:
    def test_log_likelihood_ratio_with_independent_entries(self):
        test = ConditionalTest(expected=0.1, switch=0.01, dispersion=math.inf)
        test.update(hit=np.array([True, False]), reach=np.array([5.0, 20.0]))
        hit = math.log(1 - 0.99**5) - math.log(1 - 0.9**5)
        miss = 20 * (math.log(0.99) - math.log(0.9))
        assert test.log_likelihood_ratio == pytest.approx(hit + miss)

    def test_misses_with_little_reach_are_weak_evidence(self):
        # Searches cut off after one entry say little about a low hit rate;
        # searches that read 100 entries and found nothing say a lot.
        short = ConditionalTest(expected=0.1, switch=0.01)
        long = ConditionalTest(expected=0.1, switch=0.01)
        assert short.update(np.zeros(10, dtype=bool), np.full(10, 1.0)) is None
        assert long.update(np.zeros(10, dtype=bool), np.full(10, 100.0)) == "switch"

    def test_beta_binomial_miss_probability(self):
        # a = 1, b = 9: P(no hit in r entries) = B(1, 9 + r) / B(1, 9) = 9 / (9 + r).
        test = ConditionalTest(expected=0.1, switch=0.01, dispersion=10.0)
        assert np.exp(test._log_miss(0.1, np.array([1.0, 100.0]))) == pytest.approx(
            [9 / 10, 9 / 109]
        )

    def test_large_dispersion_approaches_independent_entries(self):
        loose = ConditionalTest(expected=0.1, switch=0.01, dispersion=1e6)
        exact = ConditionalTest(expected=0.1, switch=0.01, dispersion=math.inf)
        reach = np.array([1.0, 30.0, 300.0])
        assert loose._log_miss(0.1, reach) == pytest.approx(exact._log_miss(0.1, reach), rel=1e-3)

    def test_one_long_search_is_not_decisive(self):
        # Treating 1,000 entries of one search as 1,000 independent trials
        # overstates the evidence; one candidate is one trial.
        pooled = PooledTest(expected=0.1, switch=0.01)
        independent = ConditionalTest(expected=0.1, switch=0.01, dispersion=math.inf)
        dispersed = ConditionalTest(expected=0.1, switch=0.01)
        assert pooled.update(hits=0, entries=1_000) == "switch"
        assert independent.update(np.array([False]), np.array([1_000.0])) == "switch"
        assert dispersed.update(np.array([False]), np.array([1_000.0])) is None

    def test_rejects_non_positive_dispersion(self):
        with pytest.raises(ValueError, match="dispersion"):
            ConditionalTest(expected=0.1, switch=0.01, dispersion=0.0)

    def test_hits_at_the_expected_rate_decide_stay(self):
        rng = np.random.default_rng(0)
        reach = rng.integers(1, 50, 400).astype(float)
        hit = rng.random(400) < 1 - 0.9**reach
        assert ConditionalTest(expected=0.1, switch=0.01).update(hit, reach) == "stay"

    def test_reach_below_one_counts_as_one(self):
        a = ConditionalTest(expected=0.1, switch=0.01)
        b = ConditionalTest(expected=0.1, switch=0.01)
        a.update(np.array([True]), np.array([0.0]))
        b.update(np.array([True]), np.array([1.0]))
        assert a.log_likelihood_ratio == pytest.approx(b.log_likelihood_ratio)


GRAPH = dict(n_nodes=1_000_000, n_entries=10_000_000, branching_factor=9.7)


def plan(k, anchor_share, n_candidates=1_000, **kwargs):
    return plan_query(
        query="has_within",
        max_hops=k,
        direction="out",
        engine="numpy",
        n_anchors=int(anchor_share * 1_000_000),
        anchor_volume=int(anchor_share * 10_000_000),
        n_candidates=n_candidates,
        candidate_volume=10 * n_candidates,
        **GRAPH,
        **kwargs,
    )


class TestPlannerInputs:
    def test_forward_options_carry_their_hit_rate(self):
        for option in plan(3, 0.001).options:
            if option.forward_hops:
                assert 0 < option.hit_rate <= 1
            else:
                assert option.hit_rate is None

    def test_scale_multiplies_the_hit_rate(self):
        base = {o.backward_hops: o.hit_rate for o in plan(3, 0.001).options}
        scaled = {o.backward_hops: o.hit_rate for o in plan(3, 0.001, hit_rate_scale=0.1).options}
        assert scaled[0] == pytest.approx(0.1 * base[0])

    def test_rarer_hits_than_expected_favor_deeper_splits(self):
        assert plan(3, 0.01, n_candidates=1_000).chosen.backward_hops == 0
        assert plan(3, 0.01, n_candidates=1_000, hit_rate_scale=1e-3).chosen.backward_hops > 0

    def test_small_neighborhoods_stay_with_the_candidates(self):
        # Each search is capped by its own 2-hop neighborhood, so even no hits is cheap.
        assert plan(2, 0.01, n_candidates=100, hit_rate_scale=1e-6).chosen.backward_hops == 0


def two_regions(seed=0, anchored=1_000, plain=10_000, degree=6, bridge=True):
    """Anchors packed into a small region; the candidates live in a large one with none.

    Global edge share promises the candidates frequent hits, so the planner
    searches from them, but none of their searches can ever succeed. With
    `bridge`, one edge from the anchored region into the plain one makes the
    graph a single weakly connected component, which no out-edge search from
    a candidate can use.
    """
    rng = np.random.default_rng(seed)
    n = anchored + plain
    src_a = rng.integers(0, anchored, anchored * degree)
    dst_a = rng.integers(0, anchored, anchored * degree)
    src_b = rng.integers(anchored, n, plain * degree)
    dst_b = rng.integers(anchored, n, plain * degree)
    link = [0] if bridge else []
    edges = pd.DataFrame(
        {
            "src": np.concatenate([src_a, src_b, link]).astype(np.int64),
            "dst": np.concatenate([dst_a, dst_b, [anchored] if bridge else []]).astype(np.int64),
        }
    )
    is_anchor = np.zeros(n, dtype=bool)
    is_anchor[: anchored // 2] = True
    nodes = pd.DataFrame({"id": np.arange(n), "is_anchor": is_anchor})
    candidates = np.zeros(n, dtype=bool)
    candidates[rng.choice(np.arange(anchored, n), 1_000, replace=False)] = True
    return spd.Graph.from_pandas(edges, nodes), candidates


@pytest.fixture(params=["conditional", "pooled", None])
def test_kind(request):
    with mock.patch.object(_sequential, "TEST", request.param):
        yield request.param


@pytest.mark.parametrize("engine", ENGINES)
def test_budget_alone_fires_too_late_to_switch(engine):
    # The budget trigger waits until the entries read match the cheapest
    # deeper split; by then nearly every candidate is answered.
    g, candidates = two_regions()
    with mock.patch.object(_sequential, "TEST", None):
        plan = g.has_within("is_anchor", 3, candidates=candidates, engine=engine).attrs["plan"]
    assert [r.trigger for r in plan.replans] == ["budget"]
    assert plan.replans[0].after > 900


@pytest.mark.parametrize("engine", ENGINES)
class TestReplanning:
    @pytest.mark.parametrize("kind", ["conditional", "pooled"])
    def test_switches_when_hits_are_rarer_than_planned(self, engine, kind):
        g, candidates = two_regions()
        static = g.explain("is_anchor", 3, candidates=candidates, engine=engine)
        assert static.chosen.backward_hops < 3, "precondition: planner starts forward"
        with mock.patch.object(_sequential, "TEST", kind):
            result = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        plan = result.attrs["plan"]
        assert plan.replans, "expected a replan"
        assert plan.replans[0].trigger == "sequential test"
        assert plan.replans[0].observed_rate < plan.replans[0].expected_rate
        assert plan.final.backward_hops > static.chosen.backward_hops
        assert not result.any()

    def test_answers_match_the_static_plan(self, engine, test_kind):
        g, candidates = two_regions(seed=1)
        adaptive = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        with spd.option_context("planner.adaptive", False):
            static = g.has_within("is_anchor", 3, candidates=candidates, engine=engine)
        assert not static.attrs["plan"].replans
        pd.testing.assert_series_equal(adaptive, static)

    def test_forced_strategy_never_replans(self, engine):
        g, candidates = two_regions()
        result = g.has_within(
            "is_anchor", 3, candidates=candidates, strategy="bidirectional", engine=engine
        )
        assert not result.attrs["plan"].replans
        assert result.attrs["plan"].final == result.attrs["plan"].chosen

    def test_replans_are_printed(self, engine):
        g, candidates = two_regions()
        text = str(g.has_within("is_anchor", 3, candidates=candidates, engine=engine).attrs["plan"])
        assert "replanned after" in text


def test_adaptive_option_is_validated():
    with pytest.raises(ValueError, match="planner.adaptive"):
        spd.set_option("planner.adaptive", "sometimes")


def graph_from_case(case: GraphCase) -> spd.Graph:
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)


def eager(kind):
    """Batches of one and a test that decides on almost no evidence, to replan often."""
    return mock.patch.multiple(
        _sequential,
        MIN_CANDIDATES=1,
        FIRST_BATCH=1,
        SAMPLE_SIZE=4,
        ALPHA=0.45,
        BETA=0.45,
        TEST=kind,
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["conditional", "pooled", None])
class TestReplanningAgainstOracle:
    @given(graph_cases(), st.integers(2, 4), directions, st.data())
    def test_has_within(self, engine, kind, case, k, direction, data):
        g = graph_from_case(case)
        chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
        with eager(kind):
            observed = g.has_within(
                "is_anchor", k, candidates=np.array(chosen), direction=direction, engine=engine
            )
        expected = oracle.has_within(case.n, case.edges, case.mask, k, direction)
        assert observed.tolist() == [expected[v] for v in range(case.n) if chosen[v]]

    @given(graph_cases(), st.one_of(st.none(), st.integers(1, 4)), directions, st.data())
    def test_distance_to(self, engine, kind, case, k, direction, data):
        g = graph_from_case(case)
        chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
        with eager(kind):
            observed = g.distance_to(
                "is_anchor",
                max_hops=k,
                candidates=np.array(chosen),
                direction=direction,
                engine=engine,
            )
        expected = oracle.distance_to(
            case.n, case.edges, case.mask, case.n if k is None else k, direction
        )
        observed = observed.fillna(oracle.UNREACHED).astype(int).tolist()
        assert observed == [expected[v] for v in range(case.n) if chosen[v]]


@pytest.mark.parametrize("engine", ENGINES)
def test_shared_workspace_matches_one_call(engine):
    from spiderpandas._engines import Workspace, get_engine

    g, candidates = two_regions()
    backward, forward = g._adjacencies("out")
    kernels = get_engine(engine)
    labels = kernels.multi_source_bfs(
        backward.indptr, backward.indices, g.nodes["is_anchor"].to_numpy(), 1
    ).distance
    positions = np.flatnonzero(candidates).astype(np.int64)
    whole = kernels.per_candidate_bfs(forward.indptr, forward.indices, labels, positions, 3, 2)
    workspace = Workspace(g.n_nodes)
    parts = [
        kernels.per_candidate_bfs(
            forward.indptr, forward.indices, labels, part, 3, 2, False, workspace
        )
        for part in np.array_split(positions, 7)
    ]
    assert np.array_equal(np.concatenate([p.distance for p in parts]), whole.distance)
    assert sum(p.edges_scanned for p in parts) == whole.edges_scanned
