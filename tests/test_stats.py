import numpy as np
import pandas as pd
import pytest
from hypothesis import given

import spiderpandas as spd
from strategies import graph_cases


@pytest.fixture
def graph():
    # Lois -> Hal, Lois -> Malcolm, Hal -> Malcolm, Malcolm -> Lois;
    # Francis is away at military school (isolated).
    edges = pd.DataFrame(
        {"src": ["Lois", "Lois", "Hal", "Malcolm"], "dst": ["Hal", "Malcolm", "Malcolm", "Lois"]}
    )
    nodes = pd.DataFrame(
        {
            "id": ["Lois", "Hal", "Malcolm", "Francis"],
            "in_trouble": [False, True, False, True],
            "in_charge": pd.Categorical(["yes", "no", "no", "no"]),
            "score": [0.1, 0.2, 0.3, 0.4],
            "uid": [101, 102, 103, 104],
        }
    )
    return spd.Graph.from_pandas(edges, nodes, max_categories=3)


def test_graph_level_stats(graph):
    s = graph.stats
    out_deg = np.array([2, 1, 1, 0])
    in_deg = np.array([1, 1, 2, 0])
    assert (s.n_nodes, s.n_edges, s.n_adjacent_pairs) == (4, 4, 4)
    assert s.mean_degree == pytest.approx(out_deg.mean())
    assert s.mean_in_out_degree == pytest.approx((in_deg * out_deg).mean())
    assert s.branching_factor == pytest.approx((in_deg * out_deg).mean() / out_deg.mean())
    assert (s.max_out_degree, s.max_in_degree) == (2, 2)


def test_summary_is_a_series(graph):
    summary = graph.stats.summary()
    assert summary["n_nodes"] == 4
    assert summary.name == "graph"


def test_class_table_matches_value_counts(graph):
    table = graph.stats.classes
    expected = graph.nodes["in_trouble"].value_counts()
    observed = table.loc["in_trouble", "count"]
    assert observed.to_dict() == expected.to_dict()
    assert table.loc[("in_trouble", True), "prevalence"] == pytest.approx(0.5)


def test_class_table_volumes(graph):
    table = graph.stats.classes
    # in_trouble=True: Hal (out 1, in 1) and Francis (isolated)
    assert table.loc[("in_trouble", True), "vol_out"] == 1
    assert table.loc[("in_trouble", True), "vol_in"] == 1
    assert table.loc[("in_charge", "no"), "vol_in"] == 3


def test_profiled_columns(graph):
    profiled = set(graph.stats.classes.index.get_level_values("column"))
    # floats are never profiled; uid has 4 distinct values > max_categories=3
    assert profiled == {"in_trouble", "in_charge"}


def test_most_frequent_value_first(graph):
    assert list(graph.stats.classes.loc["in_charge"].index) == ["no", "yes"]


def test_class_stats_for_combined_class(graph):
    row = graph.class_stats(spd.cls(in_trouble=True, in_charge="no"))
    assert row.to_dict() == {"count": 2, "prevalence": 0.5, "vol_out": 1, "vol_in": 1}
    assert row.name == "cls(in_trouble=True, in_charge='no')"


@given(graph_cases())
def test_volumes_match_brute_force(case):
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    g = spd.Graph.from_pandas(pd.DataFrame(case.edges, columns=["src", "dst"]), nodes)
    pairs = set(case.edges)
    anchors = {v for v in range(case.n) if case.mask[v]}
    vol_out = sum(1 for s, _ in pairs if s in anchors)
    vol_in = sum(1 for _, d in pairs if d in anchors)
    row = g.class_stats(spd.cls(is_anchor=True))
    assert (row["count"], row["vol_out"], row["vol_in"]) == (len(anchors), vol_out, vol_in)
    if anchors and len(anchors) < case.n:
        table_row = g.stats.classes.loc[("is_anchor", True)]
        assert (table_row["vol_out"], table_row["vol_in"]) == (vol_out, vol_in)
