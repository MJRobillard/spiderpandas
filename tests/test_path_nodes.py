import networkx as nx
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from strategies import directions, graph_cases, hops

ENGINES = spd.available_engines()


@st.composite
def two_sets(draw):
    case = draw(graph_cases())
    targets = draw(st.lists(st.booleans(), min_size=case.n, max_size=case.n))
    return case, targets


def build(case) -> spd.Graph:
    return spd.Graph.from_pandas(
        pd.DataFrame(case.edges, columns=["src", "dst"]), pd.DataFrame({"id": range(case.n)})
    )


@pytest.mark.parametrize("engine", ENGINES)
class TestAgainstOracle:
    @given(two_sets(), hops, directions)
    def test_hop_limited(self, engine, drawn, k, direction):
        case, targets = drawn
        observed = build(case).path_nodes(
            np.array(case.mask), np.array(targets), max_hops=k, direction=direction, engine=engine
        )
        expected = oracle.path_nodes(case.n, case.edges, case.mask, targets, k, direction)
        assert observed.tolist() == expected

    @given(two_sets(), directions)
    def test_unlimited(self, engine, drawn, direction):
        case, targets = drawn
        observed = build(case).path_nodes(
            np.array(case.mask), np.array(targets), direction=direction, engine=engine
        )
        expected = oracle.path_nodes(case.n, case.edges, case.mask, targets, None, direction)
        assert observed.tolist() == expected


@given(two_sets(), st.booleans())
def test_pruning_keeps_subset_betweenness(drawn, directed):
    # The claim the pruning rests on: NetworkX gives the same subset betweenness
    # on the graph induced by the marked nodes as on the whole graph.
    case, targets = drawn
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(case.n))
    G.add_edges_from(case.edges)
    sources = [v for v in range(case.n) if case.mask[v]]
    sinks = [v for v in range(case.n) if targets[v]]
    expected = nx.betweenness_centrality_subset(G, sources, sinks)

    on_path = build(case).path_nodes(
        np.array(case.mask), np.array(targets), direction="out" if directed else "both"
    )
    keep = set(on_path.index[on_path])
    pruned = nx.betweenness_centrality_subset(
        G.subgraph(keep).copy(), [s for s in sources if s in keep], [t for t in sinks if t in keep]
    )
    observed = {v: pruned.get(v, 0.0) for v in G}
    assert observed == pytest.approx(expected)


class TestValidation:
    def test_rejects_unknown_direction(self):
        g = spd.Graph.from_pandas(pd.DataFrame({"src": [0], "dst": [1]}))
        with pytest.raises(ValueError, match="direction"):
            g.path_nodes(g.ids == 0, g.ids == 1, direction="sideways")

    def test_rejects_negative_hops(self):
        g = spd.Graph.from_pandas(pd.DataFrame({"src": [0], "dst": [1]}))
        with pytest.raises(ValueError, match="max_hops"):
            g.path_nodes(g.ids == 0, g.ids == 1, max_hops=-1)
