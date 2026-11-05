"""Compare spiderpandas against a plain per-node BFS on a 1,000-node random graph.

The anchor set is drawn from a random seed, so each seed is a different
placement of the class. The oracle is an independent deque BFS from every node
(no multi-source trick, no networkx), so it shares no code with the engine.
"""

from collections import deque
from functools import cache

import numpy as np
import pandas as pd
import pytest

import spiderpandas as spd

N = 1_000
M = 5_000
PREVALENCE = 0.02
SEEDS = [0, 1, 2, 3, 4]
KS = [1, 2, 3]
DIRECTIONS = ["out", "in", "both"]
ENGINES = spd.available_engines()
UNREACHED = -1


@cache
def make_case(seed: int):
    rng = np.random.default_rng(seed)
    # Duplicates and self-loops are kept on purpose.
    src = rng.integers(0, N, M)
    dst = rng.integers(0, N, M)
    mask = np.zeros(N, dtype=bool)
    mask[rng.choice(N, size=int(N * PREVALENCE), replace=False)] = True
    return src, dst, mask


def build_graph(seed: int) -> spd.Graph:
    src, dst, mask = make_case(seed)
    edges = pd.DataFrame({"src": src, "dst": dst})
    nodes = pd.DataFrame({"id": np.arange(N), "is_anchor": mask})
    return spd.Graph.from_pandas(edges, nodes)


def adjacency(seed: int, direction: str) -> list[list[int]]:
    src, dst, _ = make_case(seed)
    adj: list[list[int]] = [[] for _ in range(N)]
    for s, d in zip(src.tolist(), dst.tolist(), strict=True):
        if direction in ("out", "both"):
            adj[s].append(d)
        if direction in ("in", "both"):
            adj[d].append(s)
    return adj


@cache
def bfs_oracle(seed: int, direction: str, max_hops: int):
    """(distance, distinct anchor count) per node, by one BFS from every node."""
    _, _, mask = make_case(seed)
    adj = adjacency(seed, direction)
    distance = []
    count = []
    for start in range(N):
        seen = {start: 0}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            if seen[v] == max_hops:
                continue
            for u in adj[v]:
                if u not in seen:
                    seen[u] = seen[v] + 1
                    queue.append(u)
        hits = [d for u, d in seen.items() if mask[u]]
        distance.append(min(hits) if hits else UNREACHED)
        count.append(len(hits))
    return distance, count


def as_ints(distance: pd.Series) -> list[int]:
    return distance.fillna(UNREACHED).astype(int).tolist()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("seed", SEEDS)
class TestRandomGraphAgainstBfs:
    def test_distance_to(self, engine, direction, seed):
        g = build_graph(seed)
        observed = g.distance_to("is_anchor", max_hops=3, direction=direction, engine=engine)
        expected, _ = bfs_oracle(seed, direction, 3)
        assert as_ints(observed) == expected

    @pytest.mark.parametrize("k", KS)
    def test_has_within(self, engine, direction, seed, k):
        g = build_graph(seed)
        observed = g.has_within("is_anchor", k, direction=direction, engine=engine)
        distance, _ = bfs_oracle(seed, direction, k)
        assert observed.tolist() == [d != UNREACHED for d in distance]

    @pytest.mark.parametrize("k", KS)
    def test_count_within(self, engine, direction, seed, k):
        g = build_graph(seed)
        observed = g.count_within("is_anchor", k, direction=direction, engine=engine)
        _, count = bfs_oracle(seed, direction, k)
        assert observed.tolist() == count

    @pytest.mark.parametrize("strategy", ["anchors", "candidates", "auto"])
    def test_thousand_candidates(self, engine, direction, seed, strategy):
        """Every node is a candidate, so each strategy answers the same 1,000 queries."""
        g = build_graph(seed)
        candidates = np.ones(N, dtype=bool)
        observed = g.has_within(
            "is_anchor",
            3,
            candidates=candidates,
            direction=direction,
            strategy=strategy,
            engine=engine,
        )
        distance, _ = bfs_oracle(seed, direction, 3)
        assert observed.tolist() == [d != UNREACHED for d in distance]
