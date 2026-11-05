import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas._engines import UNREACHED, Workspace, get_engine
from strategies import directions, graph_cases

ENGINES = spd.available_engines()


def graph_from_case(case):
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)


@pytest.mark.parametrize("engine", ENGINES)
@given(case=graph_cases(), k=st.one_of(st.none(), st.integers(0, 4)))
def test_sources_by_position_match_sources_by_mask(engine, case, k):
    g = graph_from_case(case)
    kernels = get_engine(engine)
    csr = g.in_csr
    by_mask = kernels.multi_source_bfs(csr.indptr, csr.indices, np.asarray(case.mask), k)
    positions = np.flatnonzero(case.mask).astype(np.int64)
    by_position = kernels.multi_source_bfs(csr.indptr, csr.indices, positions, k)
    assert np.array_equal(by_mask.distance, by_position.distance)
    assert by_mask.edges_scanned == by_position.edges_scanned
    assert by_mask.layers == by_position.layers


@pytest.mark.parametrize("engine", ENGINES)
@given(case=graph_cases(), data=st.data())
def test_shared_workspace_matches_fresh_searches(engine, case, data):
    g = graph_from_case(case)
    kernels = get_engine(engine)
    csr = g.in_csr
    workspace = Workspace(g.n_nodes)
    for _ in range(3):
        sources = np.array(data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n)))
        k = data.draw(st.one_of(st.none(), st.integers(0, 4)))
        fresh = kernels.multi_source_bfs(csr.indptr, csr.indices, sources, k)
        shared = kernels.multi_source_bfs(csr.indptr, csr.indices, sources, k, workspace)
        assert np.array_equal(fresh.distance, shared.distance)
        assert fresh.edges_scanned == shared.edges_scanned
    workspace.reset_labels()
    if workspace.labels is not None:
        assert (workspace.labels == UNREACHED).all()


@pytest.mark.parametrize("engine", ENGINES)
@given(case=graph_cases(), direction=directions, data=st.data())
def test_consecutive_queries_on_one_graph(engine, case, direction, data):
    # Queries share the graph's pooled workspace; none may see another's labels.
    g = graph_from_case(case)
    for _ in range(3):
        anchors = np.array(data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n)))
        chosen = np.array(data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n)))
        strategy = data.draw(st.sampled_from(["auto", "anchors", "candidates", "bidirectional"]))
        k = data.draw(st.integers(2 if strategy == "bidirectional" else 1, 4))
        observed = g.has_within(
            anchors, k, candidates=chosen, direction=direction, strategy=strategy, engine=engine
        )
        expected = oracle.has_within(case.n, case.edges, anchors.tolist(), k, direction)
        assert observed.tolist() == [expected[v] for v in range(case.n) if chosen[v]]


class TestMaskFastPath:
    def test_boolean_array_is_not_copied(self):
        g = graph_from_case(
            type("C", (), {"n": 3, "edges": [(0, 1)], "mask": [True, False, False]})
        )
        mask = np.array([True, False, True])
        assert g._mask(mask) is mask

    def test_wrong_shape_is_still_rejected(self):
        g = graph_from_case(
            type("C", (), {"n": 3, "edges": [(0, 1)], "mask": [True, False, False]})
        )
        with pytest.raises(ValueError, match="shape"):
            g._mask(np.array([True, False]))

    def test_boolean_series_by_id_takes_the_fast_path(self):
        g = graph_from_case(
            type("C", (), {"n": 3, "edges": [(0, 1)], "mask": [True, False, False]})
        )
        series = pd.Series([False, True, True], index=g.ids)
        assert g._mask(series).tolist() == [False, True, True]
