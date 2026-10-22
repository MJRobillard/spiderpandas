"""Sanity checks on the oracle itself, so engine tests can trust it."""

from hypothesis import given

import oracle
from strategies import directions, graph_cases, hops

# 0 -> 1 -> 2 -> 3(C),  4 isolated,  5(C) self-loop
N = 6
EDGES = [(0, 1), (1, 2), (2, 3), (5, 5)]
MASK = [False, False, False, True, False, True]


def test_distance_out():
    assert oracle.distance_to(N, EDGES, MASK, 3, "out") == [3, 2, 1, 0, -1, 0]
    assert oracle.distance_to(N, EDGES, MASK, 2, "out") == [-1, 2, 1, 0, -1, 0]


def test_distance_in_reverses_edges():
    assert oracle.distance_to(N, EDGES, MASK, 3, "in") == [-1, -1, -1, 0, -1, 0]


def test_walks_respect_multiplicity():
    edges = [(0, 1), (0, 1), (1, 2)]
    mask = [False, False, True]
    assert oracle.count_walks(3, edges, mask, 2, "out") == [2, 0, 0]


@given(graph_cases(), hops, directions)
def test_has_within_is_monotone_in_k(case, k, direction):
    a = oracle.has_within(case.n, case.edges, case.mask, k, direction)
    b = oracle.has_within(case.n, case.edges, case.mask, k + 1, direction)
    assert all(y for x, y in zip(a, b, strict=True) if x)


@given(graph_cases(), hops, directions)
def test_distinct_count_agrees_with_reach(case, k, direction):
    reach = oracle.has_within(case.n, case.edges, case.mask, k, direction)
    counts = oracle.count_distinct_within(case.n, case.edges, case.mask, k, direction)
    assert [c > 0 for c in counts] == reach


@given(graph_cases(max_nodes=10, max_edges=20), directions)
def test_zero_hop_walks_equal_mask(case, direction):
    assert oracle.count_walks(case.n, case.edges, case.mask, 0, direction) == [
        int(m) for m in case.mask
    ]
