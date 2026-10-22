# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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
