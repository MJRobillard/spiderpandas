import pytest

from spiderpandas._planner import plan_query

GRAPH = dict(n_nodes=1_000_000, n_entries=10_000_000, branching_factor=9.7)


def plan(k, anchor_share, n_candidates=1_000_000, **kwargs):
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


@pytest.mark.parametrize("k", [2, 3])
def test_rare_anchors_search_from_the_anchors(k):
    assert plan(k, 0.001).strategy == "anchors"


@pytest.mark.parametrize("k", [2, 3])
def test_common_anchors_search_from_the_candidates(k):
    # Past the crossover edge share of about 1 / mean degree.
    assert plan(k, 0.3).strategy == "candidates"


def test_few_candidates_search_from_the_candidates():
    assert plan(2, 0.01, n_candidates=100).strategy == "candidates"


def test_few_candidates_and_deep_queries_meet_in_the_middle():
    assert plan(4, 0.001, n_candidates=1_000).strategy == "bidirectional"


def test_no_anchors_costs_nothing_from_the_anchors():
    assert plan(3, 0.0).strategy == "anchors"


def test_costs_never_exceed_one_pass_for_the_anchor_search():
    anchors = next(o for o in plan(3, 0.5).options if o.strategy == "anchors")
    assert anchors.estimated_entries <= GRAPH["n_entries"]


def test_restricting_strategy():
    assert plan(3, 0.001, strategy="candidates").strategy == "candidates"


def count_plan(n_anchors, n_candidates, k=2):
    return plan_query(
        query="count_within",
        max_hops=k,
        direction="out",
        engine="numpy",
        n_anchors=n_anchors,
        anchor_volume=10 * n_anchors,
        n_candidates=n_candidates,
        candidate_volume=10 * n_candidates,
        **GRAPH,
    )


def test_counts_search_from_the_smaller_side():
    assert count_plan(1_000, 1_000_000).strategy == "anchors"
    assert count_plan(500_000, 100).strategy == "candidates"


def test_count_costs_capped_by_one_pass_per_search():
    plan = count_plan(10, 1_000_000, k=6)
    anchors = next(o for o in plan.options if o.strategy == "anchors")
    assert anchors.estimated_entries <= 10 * GRAPH["n_entries"]


def test_unknown_query():
    with pytest.raises(ValueError, match="query must be one of"):
        plan_query(
            query="pagerank",
            max_hops=2,
            direction="out",
            engine="numpy",
            n_anchors=1,
            anchor_volume=1,
            n_candidates=1,
            candidate_volume=1,
            **GRAPH,
        )
