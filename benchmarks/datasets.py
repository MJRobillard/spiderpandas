"""Benchmark graphs: synthetic power-law graphs and public SNAP datasets.

SNAP graphs are read from ``benchmarks/data/`` (gitignored). Download them
once with::

    uv run python benchmarks/datasets.py download

The files are plain edge lists; they are only ever parsed as numbers.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from bench_load import power_law_edges

DATA_DIR = Path(__file__).parent / "data"

# Directed graphs from the Stanford Large Network Dataset Collection.
SNAP = {
    "web-Google": "https://snap.stanford.edu/data/web-Google.txt.gz",
    "wiki-Talk": "https://snap.stanford.edu/data/wiki-Talk.txt.gz",
    "cit-Patents": "https://snap.stanford.edu/data/cit-Patents.txt.gz",
}


def synthetic(nodes: int, edges: int, exponent: float = 2.5, seed: int = 0) -> pd.DataFrame:
    """Power-law edge list, as used throughout the other benchmarks."""
    return power_law_edges(nodes, edges, exponent, np.random.default_rng(seed))


def snap_path(name: str) -> Path:
    return DATA_DIR / f"{name}.txt.gz"


def load_snap(name: str) -> pd.DataFrame:
    """Read a downloaded SNAP edge list as integer ``src``/``dst`` columns."""
    return pd.read_csv(
        snap_path(name),
        sep="\t",
        comment="#",
        header=None,
        names=["src", "dst"],
        dtype=np.int64,
        compression="gzip",
    )


def download(names: list[str]) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name in names:
        target = snap_path(name)
        if target.exists():
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading {SNAP[name]}")
        urllib.request.urlretrieve(SNAP[name], target)  # noqa: S310 - fixed https URLs
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage benchmark datasets.")
    parser.add_argument("command", choices=["download"])
    # argparse rejects an empty default when nargs="*" is combined with choices.
    parser.add_argument("names", nargs="*", help=f"any of {', '.join(SNAP)} (default: all)")
    args = parser.parse_args()
    unknown = sorted(set(args.names) - set(SNAP))
    if unknown:
        parser.error(f"unknown datasets {unknown}; choose from {list(SNAP)}")
    download(args.names or list(SNAP))
