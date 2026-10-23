# Benchmarks

How spiderpandas compares with other Python graph libraries on the queries it
is built for, and how the comparison is made fair. The cost model behind the
results is in [`theory.md`](theory.md).

## What is compared

Four workloads, each asked of a set of *anchor* nodes:

| workload | question | spiderpandas |
|---|---|---|
| reach | is an anchor within $k$ hops, for every node? | `has_within(anchors, k)` |
| distance | hops to the nearest anchor, unlimited, for every node | `distance_to(anchors)` |
| count | how many distinct anchors within $k$ hops, for every node? | `count_within(anchors, k)` |
| subset | is an anchor within $k$ hops, for 1,000 given nodes? | `has_within(anchors, k, candidates=...)` |

Each library answers through its fastest available route:

| library | reach / distance | count | subset |
|---|---|---|---|
| igraph | virtual super-source joined to every anchor, then `neighborhood(order=k+1)` or `bfs`; for reach, also the union of per-anchor `neighborhood(order=k)`, which needs no setup | `neighborhood(anchors, order=k)`, tallied | `neighborhood(candidates, order=k)` |
| networkit | virtual super-source, then `ReverseBFS` (no depth limit) | no depth-limited search | no depth-limited search |
| scipy | multi-source `csgraph.dijkstra(min_only=True, unweighted=True, limit=k)` on the reversed graph | no low-memory per-source output | no low-memory per-source output |
| rustworkx | multi-source `digraph_bfs_layers` on the reversed graph (no depth limit) | no depth-limited search | no depth-limited search |
| NetworkX | multi-source `bfs_layers`, stopped after $k$ layers | `single_source_shortest_path_length(cutoff=k)` per anchor | the same, per candidate |

A library without a suitable algorithm for a workload is reported as `n/a`
rather than forced through a slower route.

## Fairness rules

- **Same answers.** Every library's output is checked against
  spiderpandas' on every run; a benchmark that disagrees fails.
- **Single-threaded.** networkit and rustworkx are pinned to one thread;
  igraph, NetworkX and spiderpandas' numba engine are single-threaded.
- **Warm queries.** Every library's query time is the best of three runs
  (a run over 10 s is not repeated) after the graph is built and, for
  spiderpandas, after the numba kernels are compiled. For routes with
  per-query setup, the best query time is kept and the setup is that of the
  same run.
- **One-off costs reported separately.** *Build* is converting an edge list
  into the library's graph. *Setup* is per-query preparation, such as
  attaching and removing the super-source in igraph and networkit; it is
  excluded from query times and listed on its own.
- **Same input.** Every library is built from the same deduplicated,
  relabeled edge list. spiderpandas' build time additionally includes reading
  arbitrary node ids from a pandas DataFrame and relabeling them.
- **Reproducible.** `benchmarks/bench_libraries.py` produces every number
  here; real graphs are passed to it as edge-list files with `--edge-list`.

## Caveats

- The library comparison samples anchors: uniformly at 0.1% and 1%, and in
  proportion to degree ("hubs") at 0.1%. Real labels tend to cluster, which
  `theory.md` §8 discusses; the real-graph comparison below uses natural
  labels where the data has them.
- graph-tool is not included because it is not installable from PyPI.
- Timings come from one machine (16 cores, 25 GB, WSL2); ratios are more
  portable than absolute seconds.

## Results

> **Pending re-run.** The tables below were measured before every library was
> given best-of-three timing and before scipy was added. Re-run
> `benchmarks/bench_libraries.py` and refresh them before relying on the
> ratios, especially the ones near 1×.

Against each workload's fastest competitor, including any per-query setup,
on the 10M-edge graph:

| workload | fastest competitor | spiderpandas |
|---|---|---|
| reach, $k\in\{2,3\}$ | igraph (per-anchor neighborhoods) or networkit | 1.1–4.8× faster |
| distance, unlimited | networkit | 1.4–2.6× faster |
| count, $k=2$ | igraph | 1.3–3.5× faster |
| subset, 1,000 nodes, $k=3$ | igraph | 15–17× faster |

**How to read this.** On whole-graph queries the compiled libraries all
search outward from the anchors too, so the gap is a constant factor:
spiderpandas stops at the hop limit where networkit and rustworkx cannot,
needs no graph mutation where igraph's fastest route does, and labels nodes
in one array pass. The large gap appears where the planner changes the
algorithm: for 1,000 candidates it combines a short search from the anchors
with short searches from the candidates (`theory.md` §6), while igraph has to
expand each candidate's full $k$-hop neighborhood.

**Where spiderpandas loses.** On the 1M-edge graph igraph wins two
millisecond-scale queries (reach, $k=2$, 0.1% uniform anchors: 0.0011 s
against 0.0017 s; count: 0.0015 s against 0.0027 s). At that size the
fixed cost of a spiderpandas call (resolving the selection, planning, and
building a pandas result) is larger than the search itself.

**Setup and build.** igraph's super-source route needs about 10 s per anchor
set on the 10M-edge graph, because adding and removing a vertex rebuilds its
index; its per-anchor route avoids that and is the one compared above where it
is faster. Building the graph takes 2.8 s in spiderpandas from a pandas
DataFrame with arbitrary ids, against 8.9 s for igraph, 2.2 s for networkit
and 4.8 s for rustworkx from an already relabeled edge list.

Raw measurements are in `benchmarks/results/`.

### Synthetic power-law graph: 1M nodes, 10M edges

Query seconds; igraph super-source setup and networkit setup are excluded here and included in the speedup column.

| workload | k | anchors | spiderpandas | igraph | igraph per-anchor | networkit | rustworkx | speedup vs fastest other |
|---|---|---|---|---|---|---|---|---|
| reach | 2 | hubs 0.1% | 0.045 | 0.146 (+9.9 setup) | 0.215 | 0.525 | 3.736 | 4.8x (igraph per-anchor) |
| reach | 2 | uniform 0.1% | 0.015 | 0.016 (+9.5 setup) | 0.017 | 0.435 | 3.568 | 1.1x (igraph per-anchor) |
| reach | 2 | uniform 1.0% | 0.043 | 0.116 (+10.3 setup) | 0.207 | 0.550 | 3.874 | 4.8x (igraph per-anchor) |
| reach | 3 | hubs 0.1% | 0.235 | 0.515 (+9.5 setup) | 2.039 | 0.503 | 3.626 | 2.2x (networkit) |
| reach | 3 | uniform 0.1% | 0.038 | 0.102 (+9.7 setup) | 0.137 | 0.461 | 3.370 | 3.6x (igraph per-anchor) |
| reach | 3 | uniform 1.0% | 0.226 | 0.378 (+9.2 setup) | 1.622 | 0.407 | 3.575 | 1.8x (networkit) |
| distance | all | hubs 0.1% | 0.354 | 0.900 (+9.7 setup) | - | 0.550 | 3.744 | 1.6x (networkit) |
| distance | all | uniform 0.1% | 0.253 | 0.851 (+10.1 setup) | - | 0.647 | 3.785 | 2.6x (networkit) |
| distance | all | uniform 1.0% | 0.332 | 0.860 (+10.1 setup) | - | 0.474 | 3.460 | 1.4x (networkit) |
| count | 2 | hubs 0.1% | 0.076 | 0.262 | - | n/a | n/a | 3.5x (igraph) |
| count | 2 | uniform 0.1% | 0.019 | 0.025 | - | n/a | n/a | 1.3x (igraph) |
| count | 2 | uniform 1.0% | 0.055 | 0.189 | - | n/a | n/a | 3.5x (igraph) |
| subset (1,000) | 3 | hubs 0.1% | 0.009 | 0.158 | - | n/a | n/a | 16.8x (igraph) |
| subset (1,000) | 3 | uniform 0.1% | 0.010 | 0.172 | - | n/a | n/a | 16.5x (igraph) |
| subset (1,000) | 3 | uniform 1.0% | 0.009 | 0.136 | - | n/a | n/a | 14.7x (igraph) |

Build seconds: spiderpandas 2.8, igraph 8.9, networkit 2.2, rustworkx 4.8.

### Synthetic power-law graph: 100k nodes, 1M edges (with NetworkX)

Query seconds; igraph super-source setup and networkit setup are excluded here and included in the speedup column.

| workload | k | anchors | spiderpandas | igraph | igraph per-anchor | networkit | rustworkx | networkx | speedup vs fastest other |
|---|---|---|---|---|---|---|---|---|---|
| reach | 2 | hubs 0.1% | 0.002 | 0.003 (+0.3 setup) | 0.004 | 0.027 | 0.226 | 0.105 | 1.9x (igraph per-anchor) |
| reach | 2 | uniform 0.1% | 0.002 | 0.002 (+0.3 setup) | 0.001 | 0.027 | 0.225 | 0.037 | 0.6x (igraph per-anchor) |
| reach | 2 | uniform 1.0% | 0.003 | 0.007 (+0.2 setup) | 0.013 | 0.030 | 0.221 | 0.199 | 4.3x (igraph per-anchor) |
| reach | 3 | hubs 0.1% | 0.010 | 0.015 (+0.3 setup) | 0.028 | 0.040 | 0.254 | 0.320 | 3.0x (igraph per-anchor) |
| reach | 3 | uniform 0.1% | 0.003 | 0.007 (+0.3 setup) | 0.009 | 0.029 | 0.237 | 0.184 | 3.1x (igraph per-anchor) |
| reach | 3 | uniform 1.0% | 0.015 | 0.026 (+0.4 setup) | 0.102 | 0.039 | 0.238 | 0.422 | 2.7x (networkit) |
| distance | all | hubs 0.1% | 0.011 | 0.048 (+0.3 setup) | - | 0.029 | 0.246 | 0.419 | 2.7x (networkit) |
| distance | all | uniform 0.1% | 0.013 | 0.042 (+0.3 setup) | - | 0.036 | 0.253 | 0.349 | 2.9x (networkit) |
| distance | all | uniform 1.0% | 0.016 | 0.064 (+0.5 setup) | - | 0.036 | 0.237 | 0.409 | 2.4x (networkit) |
| count | 2 | hubs 0.1% | 0.003 | 0.006 | - | n/a | n/a | 0.028 | 2.4x (igraph) |
| count | 2 | uniform 0.1% | 0.003 | 0.002 | - | n/a | n/a | 0.008 | 0.6x (igraph) |
| count | 2 | uniform 1.0% | 0.004 | 0.015 | - | n/a | n/a | 0.054 | 3.4x (igraph) |
| subset (1,000) | 3 | hubs 0.1% | 0.004 | 0.113 | - | n/a | n/a | 0.412 | 29.1x (igraph) |
| subset (1,000) | 3 | uniform 0.1% | 0.001 | 0.124 | - | n/a | n/a | 0.383 | 85.3x (igraph) |
| subset (1,000) | 3 | uniform 1.0% | 0.001 | 0.118 | - | n/a | n/a | 0.474 | 84.2x (igraph) |

Build seconds: spiderpandas 0.2, igraph 0.5, networkit 0.1, rustworkx 0.3, networkx 3.0.

## Real graphs

`benchmarks/bench_real_graphs.py` asks the subset question, "which of these
candidates are within $k$ hops of an anchor?", on real topology, with natural
labels as anchors where the data has them. Every competitor takes its fastest
route, including answering for every node and slicing the candidates out, and
every answer is checked. Raw measurements are in
`benchmarks/results/real_graphs.csv`.

| dataset | graph | anchors | spiderpandas against the fastest other library, geometric mean (range) | configurations won |
|---|---|---|---|---|
| Higgs Twitter followers | 456,631 users, 14.9M directed edges; one component; branching factor 107.8 | sampled users (no activity file) | **104×** (50–216×) | 6 of 6 |
| Elliptic Bitcoin | 203,769 transactions, 234,355 edges; largest component 3.9% | 4,545 labeled illicit | **1.9×** (1.5–2.4×) | 3 of 3 |
| GEM energy ownership + GLEIF | 3.5M entities, 419,938 links; largest component 3.7% | 509 sanctioned; 1,310 state-owned | **1.4×** (0.85–2.9×) | 4 of 6 |
| ACTIVSg synthetic grids (10k, 25k, 70k buses) | near-planar, branching factor about 1 | 0.1% and 1% of buses | **1.0×** (0.09–3.9×) | 22 of 36 |

**Where it wins by two orders of magnitude.** The Higgs follower graph is the
shape the planner is built for: one giant component with hubs of up to 51,386
followers. Every other route either expands each candidate's huge $k$-hop
neighborhood (igraph) or searches most of the graph from the anchors
(networkit, scipy, rustworkx); spiderpandas searches from each candidate and
stops at the first anchor, or meets the anchors after one hop.

| anchors | candidates | k | spiderpandas ms | plan | fastest other, ms | speedup |
|---|---|---|---|---|---|---|
| uniform 0.1% (456) | random (1,000) | 2 | 1.66 | bidirectional h=1 | igraph per-anchor union 83.62 | 50.45x |
| uniform 0.1% (456) | random (1,000) | 3 | 1.10 | bidirectional h=1 | networkit reverse BFS 238.32 | 216.42x |
| uniform 1.0% (4,566) | random (1,000) | 2 | 3.24 | candidates h=0 | igraph per-candidate 206.85 | 63.90x |
| uniform 1.0% (4,566) | random (1,000) | 3 | 2.30 | candidates h=0 | networkit reverse BFS 203.32 | 88.41x |
| hubs 0.1% (456) | random (1,000) | 2 | 1.64 | candidates h=0 | networkit reverse BFS 201.33 | 122.77x |
| hubs 0.1% (456) | random (1,000) | 3 | 1.60 | candidates h=0 | networkit reverse BFS 268.67 | 167.48x |

**Where it is a modest win.** Elliptic is sparse (branching factor 1.1), so
every route is cheap and spiderpandas' fixed cost per call is a large share of
its time. On the ownership graph about half of GEM's energy companies
(13,640–14,683 of 27,198) share no component with an anchor and are answered
from the component labels alone; the advantage grows with $k$, where igraph's
per-anchor neighborhoods grow.

| anchors | candidates | k | spiderpandas ms | plan | fastest other, ms | speedup |
|---|---|---|---|---|---|---|
| illicit (4,545) | random (1,000) | 2 | 1.13 | candidates h=0 | igraph per-candidate, component-filtered 2.71 | 2.41x |
| illicit (4,545) | random (1,000) | 4 | 1.61 | candidates h=0 | rustworkx BFS layers 3.02 | 1.88x |
| illicit (4,545) | random (1,000) | 6 | 1.85 | bidirectional h=2 | rustworkx BFS layers 2.85 | 1.53x |

"Exposed" counts GEM energy companies within $k$ ownership links of an anchor,
treating links as undirected (so sister companies under a common parent
count); it is a screening signal, not a finding about any company.

| anchors | candidates | k | exposed | spiderpandas ms | plan | fastest other, ms | speedup |
|---|---|---|---|---|---|---|---|
| sanctioned (509) | GEM energy companies (27,198) | 2 | 1,149 | 6.25 | anchors h=2 | igraph per-anchor union 5.32 | 0.85x |
| sanctioned (509) | GEM energy companies (27,198) | 3 | 2,267 | 6.45 | anchors h=3 | igraph per-anchor union 5.62 | 0.87x |
| sanctioned (509) | GEM energy companies (27,198) | 4 | 4,201 | 7.55 | anchors h=4 | igraph per-anchor union 16.59 | 2.20x |
| state-owned (1,310) | GEM energy companies (27,198) | 2 | 5,098 | 6.13 | anchors h=2 | igraph per-anchor union 6.18 | 1.01x |
| state-owned (1,310) | GEM energy companies (27,198) | 3 | 7,687 | 7.39 | anchors h=3 | igraph per-anchor union 12.56 | 1.70x |
| state-owned (1,310) | GEM energy companies (27,198) | 4 | 10,376 | 7.83 | bidirectional h=3 | networkit super-source BFS 22.38 | 2.86x |

**Where it loses.** On the grids with 0.1% of buses as anchors (10 to 70),
igraph's union of per-anchor neighborhoods takes 0.02–0.48 ms at $k\le4$,
below spiderpandas' fixed cost per call; spiderpandas wins 5 of those 18
configurations, all at $k=4$ or 8. With 1% of buses as anchors it wins 17 of
18, up to 3.9×. Per-grid geometric means are 0.64× (10k buses), 1.07× (25k)
and 1.53× (70k).

**One-off costs.** On the Higgs graph igraph takes 13.8 s to build and 1.1 s
to label weakly connected components; spiderpandas labels them in 0.17 s.

**Data.** The Higgs graph is Network Repository's mirror of SNAP's
`higgs-social_network`; SNAP's activity file, which identifies the real early
spreaders, was not available, so anchors are sampled. GLEIF's Golden Copy is
open data; OpenSanctions' bulk files, which carry Global Energy Monitor's
Global Energy Ownership Tracker (CC BY 4.0), are free for non-commercial use.
The ACTIVSg cases are Texas A&M's synthetic grids, as distributed with
MATPOWER. The script's docstring lists every source.
