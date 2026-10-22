import pytest

from spiderpandas._planner import plan_reach

GRAPH = dict(n_nodes=1_000_000, n_entries=10_000_000, branching_factor=9.7)


def plan(k, anchor_share, n_candidates=1_000_000, **kwargs):
    return plan_reach(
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
