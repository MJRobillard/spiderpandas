from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle
import spiderpandas as spd
from spiderpandas._engines import UNREACHED, Workspace, get_engine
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


TRANSPOSE = {"out_csr": "in_csr", "in_csr": "out_csr"}


def switching(mode: str):
    """Make numba searches pull or push in parallel at every layer they may.

    Real graphs price a switch only on layers reading 65,536 entries or more;
    these graphs have a few dozen. ``"pull"`` prices every pulled layer below
    any pushed one, ``"alternate"`` pulls every other layer it prices, and
    ``"parallel"`` pushes every layer in parallel. Pulls still respect a
    budget, which the engine checks separately.
    """
    from spiderpandas._engines import numba_engine

    # GATE far above these graphs' entry counts opens the gate on every layer, yet
    # small enough that entries * GATE fits int32 with NUMBA_DISABLE_JIT, where
    # plain NumPy scalars raise or wrap instead of widening as compiled code does.
    settings = {"MIN_SWITCH_ENTRIES": 0, "GATE": 1 << 20}
    if mode == "pull":
        settings["rough_pull_cost"] = lambda *args: -1.0
    elif mode == "alternate":
        calls = iter(range(1 << 30))
        settings["rough_pull_cost"] = lambda *args: -1.0 if next(calls) % 2 else float("inf")
    else:
        settings["PARALLEL_PUSH_RATIO"] = 1 << 62  # every layer reads >= n / ratio = 0
    return mock.patch.multiple(numba_engine, **settings)


def transpose_for(g, matrix, mode):
    reverse = getattr(g, TRANSPOSE[matrix])
    return (reverse.indptr, reverse.indices) if mode != "parallel" else None


@needs_numba
class TestSwitchingLayers:
    """Pulled and parallel layers label exactly what pushing one node at a time does."""

    @pytest.mark.parametrize(("matrix", "direction"), SEARCHES)
    @pytest.mark.parametrize(
        ("mode", "threads"),
        [("pull", 1), ("alternate", 1), ("pull", 2), ("parallel", 2)],
    )
    @given(case=graph_cases(), k=st.one_of(st.none(), hops))
    def test_matches_numpy(self, matrix, direction, mode, threads, case, k):
        g = build(case)
        adjacency = getattr(g, matrix)
        mask = np.array(case.mask, dtype=bool)
        expected = get_engine("numpy").multi_source_bfs(
            adjacency.indptr, adjacency.indices, mask, k
        )
        with switching(mode):
            result = get_engine("numba").multi_source_bfs(
                adjacency.indptr,
                adjacency.indices,
                mask,
                k,
                transpose=transpose_for(g, matrix, mode),
                threads=threads,
            )
        assert result.distance.tolist() == expected.distance.tolist()
        assert result.layers == expected.layers
        assert not result.truncated
        if mode == "parallel":
            assert result.edges_scanned == expected.edges_scanned

    @pytest.mark.parametrize("mode", ["pull", "alternate", "parallel"])
    @given(case=graph_cases(), k=st.one_of(st.none(), hops), budget=st.integers(0, 80))
    def test_labels_are_exact_under_a_budget(self, mode, case, k, budget):
        g = build(case)
        mask = np.array(case.mask, dtype=bool)
        full = get_engine("numpy").multi_source_bfs(g.in_csr.indptr, g.in_csr.indices, mask, k)
        with switching(mode):
            cut = get_engine("numba").multi_source_bfs(
                g.in_csr.indptr,
                g.in_csr.indices,
                mask,
                k,
                max_entries=budget,
                transpose=transpose_for(g, "in_csr", mode),
                threads=2,
            )
        labeled = cut.distance != UNREACHED
        assert np.array_equal(cut.distance[labeled], full.distance[labeled])
        within = (full.distance != UNREACHED) & (full.distance <= cut.layers)
        assert labeled[within].all()
        assert cut.truncated == (cut.layers < full.layers)

    @pytest.mark.parametrize("mode", ["pull", "alternate", "parallel"])
    @given(case=graph_cases(), ks=st.lists(st.one_of(st.none(), hops), min_size=2, max_size=4))
    def test_shared_workspace_matches_fresh_searches(self, mode, case, ks):
        g = build(case)
        mask = np.array(case.mask, dtype=bool)
        transpose = transpose_for(g, "in_csr", mode)
        kernels = get_engine("numba")
        workspace = Workspace(case.n)
        with switching(mode):
            for k in ks:
                args = (g.in_csr.indptr, g.in_csr.indices, mask, k)
                fresh = kernels.multi_source_bfs(*args, transpose=transpose, threads=2)
                shared = kernels.multi_source_bfs(*args, workspace, transpose=transpose, threads=2)
                assert np.array_equal(fresh.distance, shared.distance)

    @given(case=graph_cases(), k=hops)
    def test_threads_option_keeps_answers(self, case, k):
        g = build(case)
        g.nodes["is_anchor"] = case.mask
        with switching("pull"):
            one = g.distance_to("is_anchor", max_hops=k)
            with spd.option_context("compute.threads", 2):
                two = g.distance_to("is_anchor", max_hops=k)
        pd.testing.assert_series_equal(one, two)


@needs_numba
class TestParallelCandidates:
    """Searches from the candidates in parallel give the sequential answers."""

    @pytest.mark.parametrize(("matrix", "direction"), SEARCHES)
    @given(case=graph_cases(), k=hops, data=st.data())
    def test_per_candidate_matches_numpy(self, matrix, direction, case, k, data):
        adjacency = getattr(build(case), matrix)
        candidates = np.array(
            data.draw(st.lists(st.integers(0, case.n - 1), min_size=20, max_size=80)),
            dtype=np.int64,
        )
        h = data.draw(st.integers(0, k))
        labels = (
            get_engine("numpy")
            .multi_source_bfs(
                getattr(build(case), TRANSPOSE[matrix]).indptr,
                getattr(build(case), TRANSPOSE[matrix]).indices,
                np.array(case.mask, dtype=bool),
                h,
            )
            .distance
        )
        workspace = Workspace(case.n)
        for reach_only in (False, True):
            args = (adjacency.indptr, adjacency.indices, labels, candidates, k, k - h, reach_only)
            expected = get_engine("numpy").per_candidate_bfs(*args)
            serial = get_engine("numba").per_candidate_bfs(*args, workspace)
            parallel = get_engine("numba").per_candidate_bfs(*args, workspace, threads=2)
            assert parallel.distance.tolist() == expected.distance.tolist()
            assert parallel.edges_scanned == serial.edges_scanned

    def test_stamps_start_over_before_they_wrap(self, monkeypatch):
        from spiderpandas._engines import numba_engine

        monkeypatch.setattr(numba_engine, "_STAMP_LIMIT", 100)
        g = spd.Graph.from_pandas(
            pd.DataFrame({"src": range(59), "dst": range(1, 60)}), compute_stats=False
        )
        labels = np.where(np.arange(60) == 59, 0, -1).astype(np.int64)
        candidates = np.arange(60, dtype=np.int64)
        workspace = Workspace(60)
        for _ in range(5):  # 300 searches, so the stamps start over at least twice
            result = numba_engine.per_candidate_bfs(
                g.out_csr.indptr,
                g.out_csr.indices,
                labels,
                candidates,
                70,
                70,
                False,
                workspace,
                threads=2,
            )
            assert result.distance.tolist() == list(range(59, -1, -1))
        assert workspace.thread_searches < 100

    @given(case=graph_cases(), k=st.integers(1, 4), data=st.data())
    def test_count_matches_numpy(self, case, k, data):
        adjacency = build(case).out_csr
        candidates = np.array(
            data.draw(st.lists(st.integers(0, case.n - 1), min_size=20, max_size=80)),
            dtype=np.int64,
        )
        limits = np.arange(1, k + 1, dtype=np.int64)
        mask = np.array(case.mask, dtype=bool)
        args = (adjacency.indptr, adjacency.indices, mask, candidates, limits)
        expected = get_engine("numpy").count_from_candidates(*args)
        parallel = get_engine("numba").count_from_candidates(*args, threads=2)
        assert np.array_equal(parallel.counts, expected.counts)
        assert (
            parallel.edges_scanned == get_engine("numba").count_from_candidates(*args).edges_scanned
        )


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_threads_option_rejects(value):
    with pytest.raises(ValueError, match="compute.threads"):
        spd.set_option("compute.threads", value)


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
        assert "numba" not in spd.available_engines()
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
