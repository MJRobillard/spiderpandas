# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Elliptic case study (`benchmarks/case_study_elliptic.py`,
  `docs/case_study_elliptic.md`): with half the labels known, hop features
  raise illicit-transaction PR-AUC from 0.788 to 0.844 on all features, and
  improve PR-AUC in all 30 seeded runs across 25-75% known labels.
- Library comparison (`benchmarks/bench_libraries.py`, `docs/benchmarks.md`)
  against igraph, networkit, rustworkx and NetworkX, each through its fastest
  available route, single-threaded, with every answer checked for agreement
  and setup and build costs reported separately. Real graphs are compared by
  passing edge-list files with `--edge-list`; raw results are kept in
  `benchmarks/results/`.
- Counting queries. `Graph.count_within` returns the number of distinct
  anchors within `k` hops of each node (exposure), choosing between one
  search per anchor and one per candidate; `Graph.count_walks` returns
  walks of exactly `k` edges ending at an anchor, as `k` sparse
  matrix-vector products; `features(..., counts=True)` adds
  `{prefix}_count_{k}` columns. Counting every node's exposure to 10,000
  anchors within 3 hops on a 10M-edge graph takes 0.47 s
  (`benchmarks/bench_counts.py`).

- Cost-based query planner. `distance_to` and `has_within` accept
  `candidates=` (any node selection) and `strategy=` (`"auto"`, `"anchors"`,
  `"candidates"`, `"bidirectional"`). The planner treats every strategy as a
  split of the hop budget between a backward search from the anchors and a
  forward search from each candidate, estimates the adjacency entries each
  split reads, and runs the cheapest. Bidirectional splits apply to reach
  queries; exact distances use the two pure strategies.
- `Graph.explain` returns the `QueryPlan` for a query without running it;
  results carry the plan used in `result.attrs["plan"]`, and
  `QueryPlan.costs()` returns the options as a DataFrame.
- Planner benchmark (`benchmarks/bench_planner.py`) timing every split
  against the planner's choice. Across 36 configurations on two graphs, the
  planner chooses the fastest split 78-81% of the time with a geometric-mean
  regret of 1.07-1.08, and is 6.7-9.2x faster on average than always
  searching from the anchors.
- Hop queries answered for every node by one search outward from the
  anchors: `Graph.distance_to` (nullable `Int64` hop counts),
  `Graph.has_within` and `Graph.features` (distance and within-k columns for
  several anchor sets, one search per set). All accept any node selection
  and `direction="out" | "in" | "both"`.
- The search kernel switches each frontier between a sorted sparse form and
  a dense scan by size, staying bounded by one pass over the edges.
- Search engines selected with the pandas-style option `compute.engine`
  (`spd.set_option`, `spd.get_option`, `spd.option_context`) or a per-call
  `engine=` argument: `numpy` (always available) and `numba` (compiled,
  installed with `pip install "spiderpandas[fast]"`); `"auto"` prefers numba.
  Every engine passes the same oracle tests.
- Per-candidate search kernel (one search per node, stopping at the first
  anchor discovered), the strategy the planner will use when anchors are
  common or candidates few.
- Direction benchmark (`benchmarks/bench_direction.py`) with a 2x2 design
  separating algorithm from implementation, plus igraph and networkit
  references. With both strategies compiled, searching from the anchors does
  51x less work and runs 55x faster at 1% anchor prevalence on a 10M-edge
  graph, and about 1,000x less work at 0.1%. The crossover sits at an anchor
  edge share of about 1 / mean degree (10% on that graph).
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

### Fixed

- The minimum-dependency CI job now tests the declared minimum versions;
  `uv run` had been restoring the newest locked versions.
