from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas import graph as graph_module
from spiderpandas._engines import UNREACHED, Workspace, get_engine
from strategies import directions, graph_cases

ENGINES = spd.available_engines()


def graph_from_case(case):
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)


class TestBudgetedKernel:
    @pytest.mark.parametrize("engine", ENGINES)
    @given(case=graph_cases(), k=st.one_of(st.none(), st.integers(0, 5)), budget=st.integers(0, 80))
    def test_labels_are_exact_up_to_the_layers_completed(self, engine, case, k, budget):
        g = graph_from_case(case)
        csr = g.in_csr
        kernels = get_engine(engine)
        sources = np.asarray(case.mask)
        full = kernels.multi_source_bfs(csr.indptr, csr.indices, sources, k)
        cut = kernels.multi_source_bfs(csr.indptr, csr.indices, sources, k, max_entries=budget)
        labeled = cut.distance != UNREACHED
        # Every label is exact; every node within `layers` hops is labeled;
        # part of the layer that crossed the budget may be labeled too.
        assert np.array_equal(cut.distance[labeled], full.distance[labeled])
        within = (full.distance != UNREACHED) & (full.distance <= cut.layers)
        assert labeled[within].all()
        assert (cut.distance[labeled] <= cut.layers + 1).all()
        assert cut.layers <= full.layers
        assert cut.truncated == (cut.layers < full.layers)
        if not cut.truncated:
            assert np.array_equal(cut.distance, full.distance)

    @given(case=graph_cases(), k=st.one_of(st.none(), st.integers(0, 5)), budget=st.integers(0, 80))
    def test_engines_agree_under_a_budget(self, case, k, budget):
        if "numba" not in ENGINES:
            pytest.skip("numba not installed")
        g = graph_from_case(case)
        csr = g.in_csr
        sources = np.asarray(case.mask)
        a = get_engine("numpy").multi_source_bfs(
            csr.indptr, csr.indices, sources, k, max_entries=budget
        )
        b = get_engine("numba").multi_source_bfs(
            csr.indptr, csr.indices, sources, k, Workspace(g.n_nodes), max_entries=budget
        )
        # The engines stop at different points inside the crossing layer.
        both = (a.distance != UNREACHED) & (b.distance != UNREACHED)
        assert np.array_equal(a.distance[both], b.distance[both])

    @pytest.mark.parametrize("engine", ENGINES)
    def test_no_budget_is_never_truncated(self, engine):
        g = graph_from_case(
            type("C", (), {"n": 3, "edges": [(0, 1), (1, 2)], "mask": [False, False, True]})
        )
        result = get_engine(engine).multi_source_bfs(
            g.in_csr.indptr, g.in_csr.indices, np.array([False, False, True])
        )
        assert not result.truncated


def lattice(side, anchors=(0,)):
    """A side x side grid graph with edges both ways: planar, so neighborhoods grow slowly."""
    ids = np.arange(side * side).reshape(side, side)
    right = np.column_stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()])
    down = np.column_stack([ids[:-1, :].ravel(), ids[1:, :].ravel()])
    pairs = np.vstack([right, down])
    edges = pd.DataFrame({"src": pairs[:, 0], "dst": pairs[:, 1]})
    flagged = np.zeros(side * side, dtype=bool)
    flagged[list(anchors)] = True
    return spd.Graph.from_pandas(
        edges, pd.DataFrame({"id": np.arange(side * side), "flagged": flagged})
    )


@pytest.mark.parametrize("engine", ENGINES)
class TestAnchorSearchFirst:
    def test_a_slowly_growing_graph_is_answered_from_the_anchors(self, engine):
        # The cost model's exponential growth overestimates the anchors' search
        # on a planar graph, so it plans per-candidate searches for every node.
        g = lattice(150, anchors=range(0, 150 * 150, 1_009))
        planned = g.explain("flagged", 8, direction="both", engine=engine)
        assert planned.chosen.backward_hops < 8, "precondition: planner avoids the anchors"
        result = g.has_within("flagged", 8, direction="both", engine=engine)
        plan = result.attrs["plan"]
        assert plan.anchor_search is not None and plan.anchor_search.finished
        assert plan.final.strategy == "anchors"
        forced = g.has_within("flagged", 8, direction="both", strategy="anchors", engine=engine)
        pd.testing.assert_series_equal(result, forced)

    def test_explain_shows_the_estimate_only(self, engine):
        g = lattice(30)
        assert g.explain("flagged", 6, direction="both", engine=engine).anchor_search is None

    def test_forced_strategies_skip_the_anchor_search(self, engine):
        g = lattice(30)
        plan = g.has_within(
            "flagged", 6, direction="both", strategy="bidirectional", engine=engine
        ).attrs["plan"]
        assert plan.anchor_search is None

    def test_anchor_search_is_printed(self, engine):
        g = lattice(150, anchors=range(0, 150 * 150, 1_009))
        assert "searched from the anchors first" in str(
            g.has_within("flagged", 8, direction="both", engine=engine).attrs["plan"]
        )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("budget_share", [0.0, 0.05, 0.3, 1.0, 10.0])
class TestAnchorSearchAgainstOracle:
    # Shrinking the budget forces every outcome: finished, stopped deeper than
    # planned, and stopped short of the planned depth.
    @given(graph_cases(), st.integers(1, 4), directions, st.data())
    def test_has_within(self, engine, budget_share, case, k, direction, data):
        g = graph_from_case(case)
        chosen = np.array(data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n)))
        with mock.patch.object(graph_module, "ANCHOR_SEARCH_BUDGET", budget_share):
            observed = g.has_within(
                "is_anchor", k, candidates=chosen, direction=direction, engine=engine
            )
        expected = oracle.has_within(case.n, case.edges, case.mask, k, direction)
        assert observed.tolist() == [expected[v] for v in range(case.n) if chosen[v]]

    @given(graph_cases(), st.one_of(st.none(), st.integers(1, 4)), directions, st.data())
    def test_distance_to(self, engine, budget_share, case, k, direction, data):
        g = graph_from_case(case)
        chosen = np.array(data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n)))
        with mock.patch.object(graph_module, "ANCHOR_SEARCH_BUDGET", budget_share):
            observed = g.distance_to(
                "is_anchor", max_hops=k, candidates=chosen, direction=direction, engine=engine
            )
        expected = oracle.distance_to(
            case.n, case.edges, case.mask, case.n if k is None else k, direction
        )
        observed = observed.fillna(oracle.UNREACHED).astype(int).tolist()
        assert observed == [expected[v] for v in range(case.n) if chosen[v]]
