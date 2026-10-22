"""Hypothesis strategies for small random graphs with a (usually rare) set of anchors."""

from __future__ import annotations

from dataclasses import dataclass

from hypothesis import strategies as st


@dataclass(frozen=True)
class GraphCase:
    n: int
    edges: list[tuple[int, int]]
    mask: list[bool]


@st.composite
def graph_cases(draw, max_nodes: int = 25, max_edges: int = 60) -> GraphCase:
    n = draw(st.integers(min_value=1, max_value=max_nodes))
    node = st.integers(min_value=0, max_value=n - 1)
    edges = draw(st.lists(st.tuples(node, node), max_size=max_edges))
    # Bias toward rare anchor sets, but still cover empty and dense masks.
    prevalence = draw(st.sampled_from([0.0, 0.02, 0.05, 0.1, 0.3, 1.0]))
    coins = draw(st.lists(st.floats(0, 1, exclude_max=True), min_size=n, max_size=n))
    return GraphCase(n=n, edges=edges, mask=[c < prevalence for c in coins])


directions = st.sampled_from(["out", "in", "both"])
hops = st.integers(min_value=0, max_value=4)
