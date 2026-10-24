import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from strategies import GraphCase, directions, graph_cases


def graph_from_case(case: GraphCase) -> spd.Graph:
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)


# Smallest hop limit each strategy applies to; see Graph.explain.
MIN_K = {"auto": 0, "anchors": 0, "candidates": 1, "bidirectional": 2}


@pytest.mark.parametrize("engine", spd.available_engines())
@pytest.mark.parametrize("strategy", list(MIN_K))
@given(case=graph_cases(), direction=directions, data=st.data())
def test_matches_oracle_across_queries(engine, strategy, case, direction, data):
    # Later queries reuse labels that earlier, possibly deeper, ones searched.
    ks = data.draw(st.lists(st.integers(MIN_K[strategy], 5), min_size=1, max_size=4))
    g = graph_from_case(case)
    prepared = g.prepare_anchors(g.members("is_anchor"), direction=direction)
    for k in ks:
        chosen = data.draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
        asked = pd.Index([v for v in range(case.n) if chosen[v]])
        observed = prepared.has_within(k, candidates=asked, strategy=strategy, engine=engine)
        expected = oracle.has_within(case.n, case.edges, case.mask, k, direction)
        assert observed.index.equals(asked)
        assert observed.tolist() == [expected[v] for v in asked]
        assert observed.name == f"within_{k}"


def test_matches_has_within(family_graph):
    g = family_graph
    prepared = g.prepare_anchors("in_trouble")
    for k in (0, 1, 3, 2):
        expected = g.has_within("in_trouble", k)
        observed = prepared.has_within(k)
        assert observed.equals(expected)
        assert observed.attrs["plan"].query == "has_within"


def test_unknown_anchor_id_is_rejected(family_graph):
    with pytest.raises(KeyError, match="'Otto'"):
        family_graph.prepare_anchors(pd.Index(["Dewey", "Otto"]))


def test_invalid_direction(family_graph):
    with pytest.raises(ValueError, match="direction"):
        family_graph.prepare_anchors("in_trouble", direction="sideways")


def test_invalid_k(family_graph):
    with pytest.raises(ValueError, match="k must be"):
        family_graph.prepare_anchors("in_trouble").has_within(-1)


def test_no_anchors(family_graph):
    prepared = family_graph.prepare_anchors(pd.Index([], dtype=object))
    assert not prepared.has_within(3).any()


@pytest.fixture
def family_graph():
    edges = pd.DataFrame(
        {
            "src": ["Francis", "Reese", "Malcolm", "Dewey", "Hal", "Lois"],
            "dst": ["Reese", "Malcolm", "Dewey", "Jamie", "Lois", "Malcolm"],
        }
    )
    nodes = pd.DataFrame(
        {
            "id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie", "Hal", "Lois", "Otis"],
            "in_trouble": [True, True, False, True, False, False, False, False],
        }
    )
    return spd.Graph.from_pandas(edges, nodes)


def test_isolated_candidates_are_answered_without_search(family_graph):
    # Otis has no edges, so no anchor shares his component.
    within = family_graph.prepare_anchors("in_trouble").has_within(
        4, candidates=pd.Index(["Otis", "Hal"])
    )
    assert within.tolist() == [False, True]
    assert within.attrs["plan"].n_isolated == 1
    assert np.array_equal(within.index, ["Otis", "Hal"])
