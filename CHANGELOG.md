# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-11-04

### Added

- `Graph.has_within_array` and `Graph.distance_to_array`: the queries of
  `has_within` and `distance_to` on arrays of internal node numbers, returning
  NumPy arrays, with no pandas objects and no query planner. On a 3,532-node,
  11,012-edge graph with 5 anchors, reach within 3 hops for every node takes
  14 µs (numba) or 76 µs (numpy engine), against 140 µs for `has_within`.
- `spiderpandas.warmup()` and `python -m spiderpandas` compile and cache every
  numba kernel up front, so the first query no longer pays 2–5 s to compile.
- Footprint benchmark (`benchmarks/bench_footprint.py`): install size, import
  and cold-start time, and graph and query memory.
- Scene-graph analytics benchmark (`benchmarks/bench_scene_analytics.py`) on
  Visual Genome: a negative result, spiderpandas 0.02–0.35× the speed of
  rustworkx there (graphs of about 4 objects).
- Rust kernels live in a separate package, `spider_rust` (its own repo): the
  multi-source search ported to Rust gives identical answers and runs
  1.2–1.8× faster on LiveJournal and 1.7–6.3× faster on a 3.5k-node graph.
- Optional `rust` engine (single-threaded, int32 CSR, opt-in via
  `compute.engine`) with all five kernels, available where `spider_rust` is
  installed. With int64 anchors, `has_within_array`
  and `distance_to_array` answer in one call on a validated graph handle:
  about 10 µs on a 3.5k-node graph, against about 30 µs with numba.
- Subset benchmark at 1 and 16 threads (`benchmarks/bench_subset_threads.py`):
  spiderpandas `has_within` and prepared anchor sets, SuiteSparse:GraphBLAS
  (python-graphblas, now in the `bench` group) and SciPy, in one session on
  the same candidate sets. Single-threaded spiderpandas answers up to 10,000
  candidates on LiveJournal 1.9–8.6× faster than GraphBLAS on 16 threads.
- `docs/use-cases/`: where subset queries on large, changing graphs fit, from
  fraud and sanctions screening to features for machine-learning models, with
  what is measured and what is still missing for each.
- Real-graph benchmark (`benchmarks/bench_real_graphs.py`): which candidates
  are within `k` hops of an anchor, against igraph, networkit, scipy,
  rustworkx and NetworkX on their fastest routes, every answer checked. On
  the Higgs Twitter follower graph (14.9M edges) spiderpandas is 43–153×
  faster than the fastest other library (geometric mean about 91× over three
  runs); on Elliptic
  with its illicit labels 1.9×, on GEM energy ownership joined to GLEIF with
  sanctioned and state-owned anchors 1.4×, and on the ACTIVSg synthetic grids
  1.0× (winning 22 of 36 configurations). Results in
  `benchmarks/results/real_graphs.csv` and `docs/benchmarks.md`.
- The search from the anchors runs first when the plan chose otherwise,
  within the chosen plan's estimated cost (`QueryPlan.anchor_search`). If it
  finishes, it is the answer; if it stops, its labels are exact to the depth
  it completed and the candidates are searched forward from there. This
  corrects the cost model where neighborhoods grow slowly: on the 70,000-bus
  ACTIVSg grid an all-buses query within 8 hops of 70 anchors went from
  5.30 ms to 0.58 ms. On the planner benchmark, where the model is mostly right, it costs
  3% in geometric mean (worst case 1.7× slower).
- Candidates in a weakly connected component without anchors are answered
  without a search, and every search's cost is capped by the anchors'
  components (`QueryPlan.n_isolated`, `QueryPlan.anchor_region_share`). The
  components are labeled once per graph by a compiled union-find, about
  0.15 s for 10M edges against 1.3 s for igraph.
- Experimental replanning, off by default (`planner.adaptive`): a query that
  searches from the candidates checks the planned hit rate against what its
  searches observe, with Wald's sequential probability ratio test, and
  switches to a deeper split when they hit too rarely. A pooled test and a
  conditional, beta-binomial one are available, with a budget trigger that
  bounds the cost. Replans are recorded in `QueryPlan.replans`;
  `QueryPlan.final` is the option that answered last.
- `bench_planner.py` compares the planner with and without the search from
  the anchors and with each replanning variant, and accepts `clustered`
  anchors and the Elliptic graph (`--elliptic DIR`, `--anchors illicit`).
- `Graph.path_nodes(sources, targets, max_hops=None)` marks the nodes on some
  walk from a source to a target, from two searches. Every source-target path
  lies inside the marked nodes, so path computations such as
  `networkx.betweenness_centrality_subset` give identical results on the
  induced subgraph. `benchmarks/bench_subset_betweenness.py` compares NetworkX
  with and without this pruning and checks every result for agreement.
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

### Changed

- The numba engine's search from the anchors is direction-optimizing
  (Beamer et al., SC 2012). A large layer is pulled instead of pushed when
  that is expected to read fewer entries: every unreached node scans its
  reverse adjacency and stops at the first node in the frontier, held as a
  bitmap. The price comes from the early-termination model of
  `docs/theory.md` §2 rather than a tuned constant, at the mean row length and
  with no per-query pass over the graph (§9). Single-threaded, a whole-graph
  search on LiveJournal (4.8M nodes, 0.1% anchors) reads 12–15M of 68.5M
  entries for k = 3–8 and takes 0.20–0.32 s, 3.5–4.6× faster than pushing
  every layer and 1.6–3.7× faster than SuiteSparse:GraphBLAS in the same run
  for k = 2–8. Searches reading fewer than 65,536 entries per layer are
  unchanged.
- The planner prices the search from the anchors with the same pulled-layer
  model when the engine is numba. On LiveJournal, whole-graph reach queries
  now stay with the search from the anchors up to 50% edge share on one
  thread, which measures as the faster side throughout.
- New option `compute.threads` (default 1). Above 1, the numba engine runs
  pulled layers, pushed layers reading at least n / 64 entries, and searches
  from the candidates estimated to read at least 250,000 entries on that many
  threads, and the planner compares options by estimated time, dividing each
  side by its measured parallel speedup. The budgeted search from the anchors
  that runs before other plans is limited by the chosen plan's estimated time
  rather than its entries (`anchor_search_budget`). On LiveJournal, 16 threads
  speed up 100,000-candidate queries by up to 2.3× and prepared ones by
  2.0–5.4×; up to 10,000 candidates the gain is nothing, as fixed costs
  dominate. Results and caveats are in `docs/benchmarks.md`.
- Queries no longer pay for the size of the graph when their searches are
  small. The search from the anchors writes into a label array kept with the
  graph and resets only the entries it set; per-candidate searches reuse its
  scratch arrays; planning reads cached degrees and the anchors' positions;
  boolean arrays and id-indexed boolean Series are used without conversion.
  Screening 54,929 candidates on the 3.5M-entity GLEIF graph went from
  24–36 ms to about 6 ms.

### Fixed

- The minimum-dependency CI job now tests the declared minimum versions;
  `uv run` had been restoring the newest locked versions.
