"""warmup runs every query type and leaves the options as it found them."""

import pytest

import spiderpandas as spd

pytest.importorskip("numba")


def test_warmup_runs_and_restores_options():
    before = (spd.get_option("compute.threads"), spd.get_option("planner.adaptive"))
    assert spd.warmup(nodes=2_000) > 0
    assert (spd.get_option("compute.threads"), spd.get_option("planner.adaptive")) == before
