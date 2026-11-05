import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import given

import spiderpandas as spd
from strategies import GraphCase, graph_cases


def edge_frame(edges, src="src", dst="dst"):
    return pd.DataFrame(edges, columns=[src, dst])


def graph_from_case(case: GraphCase) -> spd.Graph:
    nodes = pd.DataFrame({"id": range(case.n), "is_anchor": case.mask})
    return spd.Graph.from_pandas(edge_frame(case.edges), nodes)


@pytest.fixture
def small():
    # Francis -> Reese -> Malcolm, Reese -> Dewey twice, Malcolm overthinking (a self-loop),
    # and Jamie, too young to be connected to anyone.
    edges = pd.DataFrame(
        {
            "src": ["Francis", "Reese", "Reese", "Reese", "Malcolm"],
            "dst": ["Reese", "Malcolm", "Dewey", "Dewey", "Malcolm"],
        }
    )
    nodes = pd.DataFrame(
        {
            "id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"],
            "grounded": [0, 0, 1, 0, 1],
        }
    )
    return spd.Graph.from_pandas(edges, nodes)


class TestFromPandas:
    def test_node_order_fixes_internal_ids(self, small):
        assert list(small.ids) == ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"]
        assert small.nodes.index.name == "id"
        assert small.n_nodes == 5

    def test_isolated_nodes_are_kept(self, small):
        assert small.degree("out")["Jamie"] == 0
        assert small.degree("in")["Jamie"] == 0

    def test_parallel_edges_become_multiplicity(self, small):
        assert small.n_edges == 5
        reese, dewey = small.to_internal(["Reese", "Dewey"])
        assert small.out_csr[reese, dewey] == 2
        assert small.degree("out")["Reese"] == 2  # distinct neighbors Malcolm and Dewey

    def test_self_loops_are_kept(self, small):
        (malcolm,) = small.to_internal("Malcolm")
        assert small.out_csr[malcolm, malcolm] == 1

    def test_nodes_inferred_from_edges(self):
        g = spd.Graph.from_pandas(pd.DataFrame({"src": [7, 3], "dst": [3, 9]}))
        assert list(g.ids) == [7, 3, 9]
        assert g.nodes.shape == (3, 0)

    def test_custom_column_names(self):
        edges = pd.DataFrame({"from": [1], "to": [2]})
        nodes = pd.DataFrame({"node": [1, 2]})
        g = spd.Graph.from_pandas(edges, nodes, src="from", dst="to", id="node")
        assert g.n_edges == 1

    def test_extra_edge_columns_are_ignored(self):
        edges = pd.DataFrame({"src": [1], "dst": [2], "weight": [0.5]})
        assert spd.Graph.from_pandas(edges).n_edges == 1

    def test_empty_graph(self):
        g = spd.Graph.from_pandas(edge_frame([]))
        assert g.n_nodes == 0
        assert g.stats.branching_factor == 0.0

    @pytest.mark.parametrize(
        ("edges", "nodes", "message"),
        [
            ({"src": [1, None], "dst": [2, 2]}, None, "missing ids"),
            ({"src": [1], "dst": [2]}, {"id": [1, 2, 2]}, "duplicate node ids"),
            ({"src": [1], "dst": [2]}, {"id": [1, None]}, "missing ids"),
            ({"src": [1, 5], "dst": [2, 6]}, {"id": [1, 2]}, r"absent from nodes: \[5, 6\]"),
        ],
    )
    def test_invalid_input_raises(self, edges, nodes, message):
        node_frame = None if nodes is None else pd.DataFrame(nodes)
        with pytest.raises(ValueError, match=message):
            spd.Graph.from_pandas(pd.DataFrame(edges), node_frame)

    @pytest.mark.parametrize(("kwargs", "missing"), [({"src": "s"}, "'s'"), ({"id": "x"}, "'x'")])
    def test_missing_columns_raise(self, kwargs, missing):
        edges = pd.DataFrame({"src": [1], "dst": [2]})
        with pytest.raises(KeyError, match=missing):
            spd.Graph.from_pandas(edges, pd.DataFrame({"id": [1, 2]}), **kwargs)

    def test_lazy_stats(self):
        g = spd.Graph.from_pandas(edge_frame([(1, 2)]), compute_stats=False)
        assert "stats" not in vars(g)
        assert g.stats.n_nodes == 2


class TestIds:
    def test_round_trip(self, small):
        positions = small.to_internal(["Dewey", "Francis"])
        assert list(positions) == [3, 0]
        assert list(small.to_external(positions)) == ["Dewey", "Francis"]

    def test_unknown_ids_raise(self, small):
        with pytest.raises(KeyError, match="'Otto'"):
            small.to_internal(["Reese", "Otto"])


class TestClasses:
    def test_members(self, small):
        assert list(small.members(spd.cls(grounded=1))) == ["Malcolm", "Jamie"]

    def test_volume(self, small):
        grounded = spd.cls(grounded=1)
        assert small.volume(grounded, "in") == 2  # Malcolm's in-neighbors: Reese and himself
        assert small.volume(grounded, "out") == 1  # Malcolm -> Malcolm

    def test_volume_rejects_misshapen_mask(self, small):
        with pytest.raises(ValueError, match="shape"):
            small.volume([True, False])

    def test_bad_direction(self, small):
        with pytest.raises(ValueError, match="direction"):
            small.degree("both")

    def test_unknown_class_column(self, small):
        with pytest.raises(KeyError, match="unknown node columns"):
            small.members(spd.cls(nope=1))

    def test_empty_class_rejected(self):
        with pytest.raises(ValueError, match="at least one condition"):
            spd.cls()

    def test_missing_values_never_match(self):
        nodes = pd.DataFrame({"flag": pd.array([True, None, False], dtype="boolean")})
        assert list(spd.cls(flag=True).mask(nodes)) == [True, False, False]


def test_repr(small):
    assert repr(small) == "<spiderpandas.Graph: 5 nodes, 5 edges, 1 attribute column>"


@given(graph_cases())
def test_adjacency_matches_edge_list(case):
    g = graph_from_case(case)
    expected = np.zeros((case.n, case.n), dtype=np.int64)
    for s, d in case.edges:
        expected[s, d] += 1
    np.testing.assert_array_equal(g.out_csr.toarray(), expected)
    np.testing.assert_array_equal(g.in_csr.toarray(), expected.T)
    assert g.n_edges == len(case.edges)


@given(graph_cases())
def test_degrees_match_networkx(case):
    g = graph_from_case(case)
    ref = nx.DiGraph()
    ref.add_nodes_from(range(case.n))
    ref.add_edges_from(case.edges)
    assert list(g.degree("out")) == [ref.out_degree(v) for v in range(case.n)]
    assert list(g.degree("in")) == [ref.in_degree(v) for v in range(case.n)]


class TestSelections:
    grounded = ["Malcolm", "Jamie"]

    @pytest.mark.parametrize(
        "selection",
        [
            "grounded == 1",
            "grounded",  # 0/1 integers read as booleans
            spd.cls(grounded=1),
            [False, False, True, False, True],
            np.array([0, 0, 1, 0, 1]),
        ],
        ids=["query", "int-column", "cls", "list", "array"],
    )
    def test_equivalent_forms(self, small, selection):
        assert list(small.members(selection)) == self.grounded

    def test_series_from_node_table(self, small):
        assert list(small.members(small.nodes.grounded == 1)) == self.grounded

    def test_series_aligns_on_node_id(self, small):
        flags = pd.Series({"Jamie": True, "Dewey": False, "Malcolm": True, "Reese": False})
        flags["Francis"] = None
        assert list(small.members(flags)) == self.grounded

    def test_index_of_ids(self, small):
        assert list(small.members(pd.Index(["Jamie", "Malcolm"]))) == self.grounded

    def test_index_with_unknown_id_is_rejected(self, small):
        with pytest.raises(KeyError, match="'Otto'"):
            small.members(pd.Index(["Jamie", "Otto"]))

    def test_series_with_foreign_index_is_rejected(self, small):
        positional = pd.Series([False, False, True, False, True])  # RangeIndex, not node ids
        with pytest.raises(ValueError, match="indexed by node id"):
            small.members(positional)

    def test_non_boolean_values_are_rejected(self):
        nodes = pd.DataFrame({"id": [1, 2], "name": ["Hal", "Lois"]})
        g = spd.Graph.from_pandas(pd.DataFrame({"src": [1], "dst": [2]}), nodes)
        with pytest.raises(ValueError, match="must be boolean"):
            g.members("name")

    def test_scalar_expression_is_rejected(self, small):
        with pytest.raises(ValueError, match="does not evaluate to a column"):
            small.members("1 + 1")

    def test_stats_named_after_query(self, small):
        row = small.class_stats("grounded == 1")
        assert row.name == "grounded == 1"
        assert row["count"] == 2
