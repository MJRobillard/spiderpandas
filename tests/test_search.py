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
        ]
        results = [family.distance_to(f).tolist() for f in forms]
        assert all(r == results[0] for r in results)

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
