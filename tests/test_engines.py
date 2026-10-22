import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas._engines import get_engine
from strategies import GraphCase, graph_cases, hops

ENGINES = spd.available_engines()
needs_numba = pytest.mark.skipif("numba" not in ENGINES, reason="numba not installed")

# Oracle direction for each adjacency: rows of out_csr are out-neighbors.
SEARCHES = [("out_csr", "out"), ("in_csr", "in")]


def build(case: GraphCase) -> spd.Graph:
    return spd.Graph.from_pandas(
        pd.DataFrame(case.edges, columns=["src", "dst"]),
        pd.DataFrame({"id": range(case.n)}),
        compute_stats=False,
    )


def anchor_labels(mask) -> np.ndarray:
    return np.where(np.array(mask, dtype=bool), 0, -1).astype(np.int64)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(("matrix", "direction"), SEARCHES)
@given(case=graph_cases(), k=st.one_of(st.none(), hops), data=st.data())
def test_per_candidate_matches_oracle(engine, matrix, direction, case, k, data):
    adjacency = getattr(build(case), matrix)
    candidates = data.draw(st.lists(st.integers(0, case.n - 1), max_size=2 * case.n))
    result = get_engine(engine).per_candidate_bfs(
        adjacency.indptr,
        adjacency.indices,
        anchor_labels(case.mask),
        np.array(candidates, dtype=np.int64),
        k,
        None,
        False,
    )
    expected = oracle.distance_to(
        case.n, case.edges, case.mask, case.n if k is None else k, direction
    )
    assert result.distance.tolist() == [expected[v] for v in candidates]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("forward", "backward", "direction"),
    [("out_csr", "in_csr", "out"), ("in_csr", "out_csr", "in")],
)
@given(case=graph_cases(), k=hops, data=st.data())
def test_every_split_is_exact(engine, forward, backward, direction, case, k, data):
    """Backward h hops from the anchors, then forward k - h from each candidate."""
    g = build(case)
    h = data.draw(st.integers(0, k))
    kernels = get_engine(engine)
    back, fwd = getattr(g, backward), getattr(g, forward)
    labels = kernels.multi_source_bfs(
        back.indptr, back.indices, np.array(case.mask, dtype=bool), h
    ).distance
    candidates = np.arange(case.n, dtype=np.int64)
    exact = kernels.per_candidate_bfs(fwd.indptr, fwd.indices, labels, candidates, k, k - h, False)
    assert exact.distance.tolist() == oracle.distance_to(
        case.n, case.edges, case.mask, k, direction
    )
    # Reach-only searches stop at the first labeled node: reach stays exact.
    reach = kernels.per_candidate_bfs(fwd.indptr, fwd.indices, labels, candidates, k, k - h, True)
    assert (reach.distance >= 0).tolist() == oracle.has_within(
        case.n, case.edges, case.mask, k, direction
    )
    assert reach.edges_scanned <= exact.edges_scanned


@needs_numba
@pytest.mark.parametrize(("matrix", "direction"), SEARCHES)
@given(case=graph_cases(), k=st.one_of(st.none(), hops))
def test_multi_source_engines_agree_exactly(matrix, direction, case, k):
    adjacency = getattr(build(case), matrix)
    mask = np.array(case.mask, dtype=bool)
    results = [
        get_engine(name).multi_source_bfs(adjacency.indptr, adjacency.indices, mask, k)
        for name in ("numpy", "numba")
    ]
    assert results[0].distance.tolist() == results[1].distance.tolist()
    assert results[0].edges_scanned == results[1].edges_scanned
    assert results[0].layers == results[1].layers


@needs_numba
@given(case=graph_cases(), k=hops)
def test_compiled_per_candidate_never_reads_more(case, k):
    adjacency = build(case).out_csr
    labels = anchor_labels(case.mask)
    candidates = np.arange(case.n, dtype=np.int64)
    numpy_result, numba_result = (
        get_engine(name).per_candidate_bfs(
            adjacency.indptr, adjacency.indices, labels, candidates, k, None, False
        )
        for name in ("numpy", "numba")
    )
    assert numba_result.edges_scanned <= numpy_result.edges_scanned


class TestEngineSelection:
    def test_auto_prefers_numba_when_installed(self):
        expected = "numba" if "numba" in ENGINES else "numpy"
        assert get_engine("auto").name == expected

    def test_explicit_numpy(self):
        assert get_engine("numpy").name == "numpy"

    def test_unknown_engine(self):
        with pytest.raises(ValueError, match="unknown engine 'cuda'"):
            get_engine("cuda")

    def test_numba_missing_raises_helpful_error(self, monkeypatch):
        monkeypatch.setattr("spiderpandas._engines._numba_installed", lambda: False)
        assert spd.available_engines() == ["numpy"]
        assert get_engine("auto").name == "numpy"
        with pytest.raises(ImportError, match=r"spiderpandas\[fast\]"):
            get_engine("numba")

    def test_per_call_engine_overrides_option(self):
        g = spd.Graph.from_pandas(pd.DataFrame({"src": [1], "dst": [2]}))
        with spd.option_context("compute.engine", "numba"):
            assert g.has_within([False, True], 1, engine="numpy").tolist() == [True, True]


class TestOptions:
    def test_default_is_auto(self):
        assert spd.get_option("compute.engine") == "auto"

    def test_set_and_restore(self):
        with spd.option_context("compute.engine", "numpy"):
            assert spd.get_option("compute.engine") == "numpy"
        assert spd.get_option("compute.engine") == "auto"

    def test_restored_after_error(self):
        with pytest.raises(RuntimeError), spd.option_context("compute.engine", "numpy"):
            raise RuntimeError
        assert spd.get_option("compute.engine") == "auto"

    def test_set_option_persists(self):
        try:
            spd.set_option("compute.engine", "numpy")
            assert spd.get_option("compute.engine") == "numpy"
        finally:
            spd.set_option("compute.engine", "auto")

    def test_invalid_value(self):
        with pytest.raises(ValueError, match="compute.engine must be one of"):
            spd.set_option("compute.engine", "gpu")

    def test_unknown_key(self):
        with pytest.raises(KeyError, match="no option 'display.width'"):
            spd.get_option("display.width")

    def test_odd_arguments(self):
        with pytest.raises(ValueError, match="alternating"), spd.option_context("compute.engine"):
            pass


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("forward", "backward", "direction"),
    [("out_csr", "in_csr", "out"), ("in_csr", "out_csr", "in")],
)
@given(case=graph_cases(), limits=st.lists(hops, min_size=1, max_size=3, unique=True))
def test_count_kernels_match_oracle(engine, forward, backward, direction, case, limits):
    g = build(case)
    kernels = get_engine(engine)
    mask = np.array(case.mask, dtype=bool)
    ordered = np.array(sorted(limits), dtype=np.int64)
    back, fwd = getattr(g, backward), getattr(g, forward)
    from_anchors = kernels.count_from_anchors(
        back.indptr, back.indices, np.flatnonzero(mask), ordered, case.n
    )
    from_candidates = kernels.count_from_candidates(
        fwd.indptr, fwd.indices, mask, np.arange(case.n, dtype=np.int64), ordered
    )
    for j, k in enumerate(ordered):
        expected = oracle.count_distinct_within(case.n, case.edges, case.mask, int(k), direction)
        assert from_anchors.counts[:, j].tolist() == expected
        assert from_candidates.counts[:, j].tolist() == expected


@needs_numba
@given(case=graph_cases(), limits=st.lists(hops, min_size=1, max_size=3, unique=True))
def test_count_engines_read_the_same_entries(case, limits):
    g = build(case)
    mask = np.array(case.mask, dtype=bool)
    ordered = np.array(sorted(limits), dtype=np.int64)
    results = [
        get_engine(name).count_from_anchors(
            g.in_csr.indptr, g.in_csr.indices, np.flatnonzero(mask), ordered, case.n
        )
        for name in ("numpy", "numba")
    ]
    assert results[0].edges_scanned == results[1].edges_scanned
