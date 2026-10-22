"""Load-time benchmark: build a Graph from a synthetic power-law edge list.

Usage::

    uv run python benchmarks/bench_load.py [--nodes 1000000] [--edges 10000000]
"""

from __future__ import annotations

import argparse
import resource
import time

import numpy as np
import pandas as pd

import spiderpandas as spd


def power_law_edges(n: int, m: int, exponent: float, rng: np.random.Generator) -> pd.DataFrame:
    """Sample m edges whose endpoints follow a Zipf-like popularity over n nodes."""
    weights = 1.0 / np.arange(1, n + 1) ** (1.0 / (exponent - 1.0))
    weights /= weights.sum()
    src = rng.choice(n, size=m, p=weights)
    dst = rng.choice(n, size=m, p=rng.permutation(weights))
    return pd.DataFrame({"src": src, "dst": dst})


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=1_000_000)
    parser.add_argument("--edges", type=int, default=10_000_000)
    parser.add_argument("--prevalence", type=float, default=0.005)
    parser.add_argument("--exponent", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    edges = power_law_edges(args.nodes, args.edges, args.exponent, rng)
    nodes = pd.DataFrame(
        {
            "id": np.arange(args.nodes),
            "is_dead": rng.random(args.nodes) < args.prevalence,
            "segment": rng.integers(0, 8, args.nodes),
        }
    )
    baseline = peak_rss_mb()

    start = time.perf_counter()
    g = spd.Graph.from_pandas(edges, nodes, compute_stats=False)
    built = time.perf_counter()
    stats = g.stats
    done = time.perf_counter()

    print(g)
    print(f"build      {built - start:8.2f} s")
    print(f"stats      {done - built:8.2f} s")
    print(f"peak RSS   {peak_rss_mb():8.0f} MB  (inputs alone: {baseline:.0f} MB)")
    print(f"branching factor  {stats.branching_factor:.1f}  (mean degree {stats.mean_degree:.1f})")
    print(stats.classes.loc["is_dead"])


if __name__ == "__main__":
    main()
