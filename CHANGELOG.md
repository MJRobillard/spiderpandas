# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Hop queries answered for every node by one search outward from the
  anchors: `Graph.distance_to` (nullable `Int64` hop counts),
  `Graph.has_within` and `Graph.features` (distance and within-k columns for
  several anchor sets, one search per set). All accept any node selection
  and `direction="out" | "in" | "both"`.
- The search kernel switches each frontier between a sorted sparse form and
  a dense scan by size, staying bounded by one pass over the edges.
- Direction benchmark (`benchmarks/bench_direction.py`): at 1% anchor
  prevalence on a 10M-edge graph, 99x less work than per-candidate search
  with early termination, and 2-15x faster than SciPy's compiled
  multi-source shortest paths across all measured settings. The work
  crossover lies between 30% and 50% of edge volume.
- `Graph.from_pandas` builds a graph from an edge table and an optional node
  table. Node ids of any hashable type are mapped to internal positions;
  parallel edges are kept as multiplicities and self-loops are preserved.
- Out- and in-adjacency stored as `scipy.sparse.csr_array`, so searches cost
  the same in either direction.
- Load-time statistics (`Graph.stats`): node and edge counts, mean degree,
  branching factor, and a per-class table of count, prevalence and edge
  volume for every low-cardinality attribute column.
- Node selections accepted wherever a set of nodes is expected: query
  strings evaluated like `DataFrame.eval` (`"is_fraud"`,
  `"risk == 'high' and age > 30"`), boolean Series indexed by node id,
  positional boolean arrays, and class predicates built with `spd.cls(...)`.
- `Graph.members`, `Graph.class_stats`, `Graph.volume` and `Graph.degree`.
- `docs/theory.md`: the cost model behind searching outward from rare anchors,
  including its mapping onto Amazon Neptune.
- Load benchmark (`benchmarks/bench_load.py`): 10M edges over 1M nodes build
  in 1.5 s with statistics in 0.06 s (peak RSS 811 MB, of which 388 MB is the
  input frames), measured on a laptop under WSL2 with Python 3.13.
