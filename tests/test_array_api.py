"""The array-returning queries answer exactly what the pandas ones do."""

import numpy as np
import pandas as pd
import pytest

import spiderpandas as spd

ENGINES = spd.available_engines()


def random_graph(seed: int, n: int = 300, m: int = 700) -> spd.Graph:
    rng = np.random.default_rng(seed)
    edges = pd.DataFrame({"src": rng.integers(0, n, m), "dst": rng.integers(0, n, m)})
    return spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(n)}))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("direction", ["out", "in", "both"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_pandas_queries(engine, direction, seed):
    g = random_graph(seed)
    rng = np.random.default_rng(seed + 10)
    positions = np.sort(rng.choice(g.n_nodes, 12, replace=False))
    mask = np.zeros(g.n_nodes, dtype=bool)
    mask[positions] = True
    candidates = rng.choice(g.n_nodes, 40, replace=False)
    for anchors in (mask, positions):
        for k in (1, 2, 4):
            want = g.has_within(mask, k, direction=direction, engine=engine).to_numpy()
            got = g.has_within_array(anchors, k, direction=direction, engine=engine)
            assert got.dtype == bool
            assert np.array_equal(got, want)
            subset = g.has_within_array(anchors, k, candidates, direction=direction, engine=engine)
            assert np.array_equal(subset, want[candidates])
        for max_hops in (None, 3):
            want = g.distance_to(mask, max_hops=max_hops, direction=direction, engine=engine)
            want = want.fillna(-1).to_numpy(dtype=np.int64)
            got = g.distance_to_array(anchors, max_hops, direction=direction, engine=engine)
            assert np.array_equal(got, want)
            subset = g.distance_to_array(anchors, max_hops, candidates, direction=direction)
            assert np.array_equal(subset, want[candidates])


def test_results_are_not_the_workspace():
    g = random_graph(0)
    first = g.distance_to_array([0, 1])
    snapshot = first.copy()
    g.distance_to_array([5])
    g.has_within_array([7], 3)
    assert np.array_equal(first, snapshot)


def test_no_anchors_reaches_nothing():
    g = random_graph(0)
    assert not g.has_within_array([], 3).any()
    assert (g.distance_to_array(np.zeros(g.n_nodes, dtype=bool)) == -1).all()


def test_rejects_bad_input():
    g = random_graph(0)
    with pytest.raises(IndexError):
        g.has_within_array([g.n_nodes], 2)
    with pytest.raises(IndexError):
        g.has_within_array([-1], 2)
    with pytest.raises(ValueError):
        g.has_within_array(np.zeros(3, dtype=bool), 2)
    with pytest.raises(TypeError):
        g.has_within_array([0.5], 2)
    with pytest.raises(IndexError):
        g.has_within_array([0], 2, candidates=[g.n_nodes])
    with pytest.raises(ValueError):
        g.has_within_array([0], -1)
