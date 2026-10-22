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
| rustworkx | multi-source `digraph_bfs_layers` on the reversed graph (no depth limit) | no depth-limited search | no depth-limited search |
| NetworkX | multi-source `bfs_layers`, stopped after $k$ layers | `single_source_shortest_path_length(cutoff=k)` per anchor | the same, per candidate |

A library without a suitable algorithm for a workload is reported as `n/a`
rather than forced through a slower route.

## Fairness rules

- **Same answers.** Every library's output is checked against
  spiderpandas' on every run; a benchmark that disagrees fails.
- **Single-threaded.** networkit and rustworkx are pinned to one thread;
  igraph, NetworkX and spiderpandas' numba engine are single-threaded.
- **Warm queries.** Query times are the best of three runs after the graph is
  built and, for spiderpandas, after the numba kernels are compiled.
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

- The real-world graphs carry no fraud labels, so anchors are sampled on real
  topology: uniformly at 0.1% and 1%, and in proportion to degree ("hubs") at
  0.1%. Real labels tend to cluster, which `theory.md` §8 discusses.
- graph-tool is not included because it is not installable from PyPI.
- Timings come from one machine (16 cores, 25 GB, WSL2); ratios are more
  portable than absolute seconds.

## Results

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
millisecond-scale queries (0.002 s against 0.003 s). At that size the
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

Results on real topologies, from the Stanford Large Network Dataset
Collection, are added once those graphs are measured.
