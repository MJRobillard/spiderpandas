"""Latency of the array API on a scene-graph-sized graph, per engine.

Gate for the Rust engine (spider_rust, docs/rust-spike.md): ``has_within_array``
on 3.5k nodes and 11k edges in at most 15 microseconds, median of many calls.

Usage::

    python benchmarks/bench_small_graph.py [--nodes 3532 --edges 11012]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

import spiderpandas as spd


def median_us(fn: Callable[[], object], repeat: int) -> float:
    for _ in range(50):
        fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2] * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=3532)
    parser.add_argument("--edges", type=int, default=11012)
    parser.add_argument("--repeat", type=int, default=2000)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    weights = 1 / np.arange(1, args.nodes + 1) ** 0.8
    weights /= weights.sum()
    edges = pd.DataFrame(
        {
            "src": rng.integers(0, args.nodes, args.edges),
            "dst": rng.choice(args.nodes, args.edges, p=weights),
        }
    )
    nodes = pd.DataFrame({"id": np.arange(args.nodes)})
    g = spd.Graph.from_pandas(edges, nodes)
    anchors = rng.choice(args.nodes, 3, replace=False)
    mask = np.zeros(args.nodes, dtype=bool)
    mask[rng.choice(args.nodes, args.nodes // 10, replace=False)] = True
    print(f"{g.n_nodes} nodes, {g.n_edges} edges, {len(anchors)} anchors")
    print(f"{'engine':8} {'has_within_array':>18} {'distance_to_array':>18}   (median us)")
    for engine in spd.available_engines():
        reach = median_us(
            lambda e=engine: g.has_within_array(anchors, 3, mask, engine=e), args.repeat
        )
        dist = median_us(
            lambda e=engine: g.distance_to_array(anchors, 3, mask, engine=e), args.repeat
        )
        print(f"{engine:8} {reach:18.1f} {dist:18.1f}")


if __name__ == "__main__":
    main()
