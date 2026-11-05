"""Brute-force reference implementations every spiderpandas strategy must match.

Deliberately naive: one forward traversal per node, no planner, no clever
data structures. Correctness here is the contract; speed is irrelevant.

Conventions (shared with the engine):
- Nodes are integers ``0..n-1``; ``edges`` is a list of ``(src, dst)`` pairs and
  may contain duplicates and self-loops.
- ``mask[i]`` is True when node ``i`` is an anchor (a member of the set C).
- ``direction="out"`` follows edges src -> dst from the query node, ``"in"``
  follows them backwards, ``"both"`` ignores direction.
- A node in C is at distance 0 from C, so it counts as "within k" for any k >= 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx

Edge = tuple[int, int]
UNREACHED = -1


def _digraph(n: int, edges: Sequence[Edge], direction: str) -> nx.DiGraph | nx.Graph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    if direction == "out":
        return g
    if direction == "in":
        return g.reverse(copy=True)
    if direction == "both":
        return g.to_undirected()
    raise ValueError(f"unknown direction {direction!r}")


def distance_to(
    n: int, edges: Sequence[Edge], mask: Sequence[bool], max_hops: int, direction: str = "out"
) -> list[int]:
    """Hops from each node to its nearest C node, or UNREACHED beyond ``max_hops``."""
    g = _digraph(n, edges, direction)
    out = []
    for v in range(n):
        lengths = nx.single_source_shortest_path_length(g, v, cutoff=max_hops)
        hits = [d for u, d in lengths.items() if mask[u]]
        out.append(min(hits) if hits else UNREACHED)
    return out


def has_within(
    n: int, edges: Sequence[Edge], mask: Sequence[bool], k: int, direction: str = "out"
) -> list[bool]:
    return [d != UNREACHED for d in distance_to(n, edges, mask, k, direction)]


def count_distinct_within(
    n: int, edges: Sequence[Edge], mask: Sequence[bool], k: int, direction: str = "out"
) -> list[int]:
    """Number of distinct C nodes reachable within ``k`` hops (including the node itself)."""
    g = _digraph(n, edges, direction)
    return [
        sum(1 for u in nx.single_source_shortest_path_length(g, v, cutoff=k) if mask[u])
        for v in range(n)
    ]


def count_walks(
    n: int, edges: Sequence[Edge], mask: Sequence[bool], k: int, direction: str = "out"
) -> list[int]:
    """Number of walks of exactly ``k`` edges from each node ending at a C node.

    Walks respect edge multiplicity and may revisit nodes. Enumerated by
    explicit DFS (exponential), so keep inputs tiny.
    """
    adj: list[list[int]] = [[] for _ in range(n)]
    for s, d in edges:
        if direction in ("out", "both"):
            adj[s].append(d)
        if direction in ("in", "both") and not (direction == "both" and s == d):
            adj[d].append(s)

    def walks_from(v: int, remaining: int) -> int:
        if remaining == 0:
            return int(bool(mask[v]))
        return sum(walks_from(u, remaining - 1) for u in adj[v])

    return [walks_from(v, k) for v in range(n)]


def path_nodes(
    n: int,
    edges: Sequence[Edge],
    sources: Sequence[bool],
    targets: Sequence[bool],
    max_hops: int | None,
    direction: str = "out",
) -> list[bool]:
    """Whether some source reaches each node and it reaches some target, within ``max_hops``."""
    g = _digraph(n, edges, direction)
    lengths = dict(nx.all_pairs_shortest_path_length(g))
    limit = 2 * n if max_hops is None else max_hops  # d(S, v) + d(v, T) < 2n
    return [
        any(
            sources[s]
            and targets[t]
            and v in lengths[s]
            and t in lengths[v]
            and lengths[s][v] + lengths[v][t] <= limit
            for s in range(n)
            for t in range(n)
        )
        for v in range(n)
    ]
