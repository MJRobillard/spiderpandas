import pytest

from spiderpandas._planner import plan_query

GRAPH = dict(n_nodes=1_000_000, n_entries=10_000_000, branching_factor=9.7)


def plan(k, anchor_share, n_candidates=1_000_000, engine="numpy", **kwargs):
    return plan_query(
        query="has_within",
        max_hops=k,
        direction="out",
        engine=engine,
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


def test_pulled_layers_keep_common_anchors_on_the_anchor_side():
    # The compiled engine pulls large layers, so the search from the anchors
    # reads far fewer than m entries; with every node a candidate it stays
    # cheaper than per-candidate search well past the push-only crossover.
    assert plan(3, 0.3).strategy == "candidates"
    compiled = plan(3, 0.3, engine="numba")
    assert compiled.strategy == "anchors"
    assert compiled.chosen.estimated_entries < GRAPH["n_entries"] / 2


def test_threads_move_common_anchors_to_the_candidates():
    # Searches from the candidates gain more from threads than the search
    # from the anchors, so the crossover moves to a lower edge share.
    threaded = plan(3, 0.3, engine="numba", threads=16)
    assert threaded.strategy == "candidates"
    assert all(o.estimated_time is not None for o in threaded.options)
    assert plan(3, 0.001, engine="numba", threads=16).strategy == "anchors"


def test_anchor_search_budget_is_time_not_entries():
    from spiderpandas._planner import anchor_search_budget

    one = plan(3, 0.01, n_candidates=10_000, engine="numba")
    many = plan(3, 0.01, n_candidates=10_000, engine="numba", threads=16)
    assert anchor_search_budget(one) == pytest.approx(one.chosen.estimated_entries, abs=1)
    # The chosen plan finishes sooner with threads, so the search from the
    # anchors gets fewer entries, though more than its time alone would buy.
    assert many.chosen.cost < anchor_search_budget(many) < many.chosen.estimated_entries


def test_only_the_compiled_engine_uses_threads():
    numpy_plan = plan(3, 0.3, threads=16)
    assert numpy_plan.threads == 1
    assert all(o.estimated_time is None for o in numpy_plan.options)


def test_small_searches_from_the_candidates_stay_single_threaded():
    from spiderpandas._planner import forward_threads

    small = plan(2, 0.01, n_candidates=10, engine="numba", threads=16)
    large = plan(3, 0.3, engine="numba", threads=16, strategy="candidates")
    assert forward_threads(small) == 1
    assert forward_threads(large) == 16
