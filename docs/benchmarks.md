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
  igraph, NetworkX and spiderpandas' numba engine are single-threaded. The
  one exception is the multithreaded comparison with SuiteSparse:GraphBLAS at
  the end of this page, where both libraries run at the same thread count.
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

The two synthetic-graph tables were re-run on 2026-10-26 with best-of-three
timing and scipy included (`benchmarks/bench_libraries.py`; tables written by
`benchmarks/tabulate_libraries.py` from `benchmarks/results/libraries_synthetic_*.csv`).
They replace an earlier run that predated both changes; spiderpandas' own
times also moved with the code since then (unlimited-depth distance on the
10M-edge graph is 0.07–0.08 s, down from 0.25–0.35 s), so do not mix the two.

Against each workload's fastest competitor, including any per-query setup,
on the 10M-edge graph:

| workload | fastest competitor | spiderpandas |
|---|---|---|
| reach, $k\in\{2,3\}$ | igraph (per-anchor neighborhoods) or scipy | 1.1–6.3× faster |
| distance, unlimited | scipy or networkit | 5.5–6.0× faster |
| count, $k=2$ | igraph | 1.1–2.9× faster |
| subset, 1,000 nodes, $k=3$ | igraph | 20–25× faster |

**How to read this.** On whole-graph queries the compiled libraries all
search outward from the anchors too, so the gap is a constant factor:
spiderpandas stops at the hop limit where networkit and rustworkx cannot,
needs no graph mutation where igraph's fastest route does, and labels nodes
in one array pass. The large gap appears where the planner changes the
algorithm: for 1,000 candidates it combines a short search from the anchors
with short searches from the candidates (`theory.md` §6), while igraph has to
expand each candidate's full $k$-hop neighborhood.

**Where spiderpandas loses.** On the 1M-edge graph igraph wins two
millisecond-scale queries (reach, $k=2$, 0.1% uniform anchors: 0.0013 s
against 0.0014 s; count: 0.0016 s against 0.0019 s). At that size the
fixed cost of a spiderpandas call (resolving the selection, planning, and
building a pandas result) is larger than the search itself. The same fixed
cost decides the ConceptNet comparison below.

**Setup and build.** igraph's super-source route needs about 10 s per anchor
set on the 10M-edge graph, because adding and removing a vertex rebuilds its
index; its per-anchor route avoids that and is the one compared above where it
is faster. Building the graph takes 2.1 s in spiderpandas from a pandas
DataFrame with arbitrary ids, against 6.7 s for igraph, 2.1 s for networkit,
4.2 s for rustworkx and 0.6 s for scipy from an already relabeled edge list.

Raw measurements are in `benchmarks/results/`.

### Synthetic power-law graph: 1M nodes, 10M edges

Query seconds; igraph super-source setup and networkit setup are excluded here and included in the speedup column. networkit and rustworkx search without a depth limit, so their reach times do not depend on k.

| workload | k | anchors | spiderpandas | igraph | igraph per-anchor | networkit | scipy | rustworkx | speedup vs fastest other |
|---|---|---|---|---|---|---|---|---|---|
| reach | 2 | hubs 0.1% | 0.059 | 0.111 (+9.6 setup) | 0.260 | 0.551 | 0.234 | 3.396 | 3.94x (scipy) |
| reach | 2 | uniform 0.1% | 0.016 | 0.015 (+8.9 setup) | 0.018 | 0.457 | 0.050 | 3.440 | 1.12x (igraph per-anchor) |
| reach | 2 | uniform 1.0% | 0.045 | 0.087 (+8.8 setup) | 0.188 | 0.461 | 0.196 | 3.441 | 4.19x (igraph per-anchor) |
| reach | 3 | hubs 0.1% | 0.064 | 0.489 (+9.4 setup) | 1.880 | 0.439 | 0.404 | 3.686 | 6.29x (scipy) |
| reach | 3 | uniform 0.1% | 0.046 | 0.088 (+9.5 setup) | 0.163 | 0.495 | 0.182 | 3.315 | 3.53x (igraph per-anchor) |
| reach | 3 | uniform 1.0% | 0.059 | 0.391 (+9.2 setup) | 1.454 | 0.413 | 0.364 | 3.346 | 6.17x (scipy) |
| distance | all | hubs 0.1% | 0.083 | 0.840 (+10.8 setup) | n/a | 0.499 | 0.459 | 3.686 | 5.50x (scipy) |
| distance | all | uniform 0.1% | 0.074 | 0.787 (+9.1 setup) | n/a | 0.408 | 0.445 | 3.389 | 5.56x (networkit) |
| distance | all | uniform 1.0% | 0.077 | 0.771 (+9.4 setup) | n/a | 0.464 | 0.463 | 3.808 | 6.01x (scipy) |
| count | 2 | hubs 0.1% | 0.080 | 0.219 | n/a | n/a | n/a | n/a | 2.74x (igraph) |
| count | 2 | uniform 0.1% | 0.016 | 0.018 | n/a | n/a | n/a | n/a | 1.11x (igraph) |
| count | 2 | uniform 1.0% | 0.074 | 0.211 | n/a | n/a | n/a | n/a | 2.86x (igraph) |
| subset | 3 | hubs 0.1% | 0.006 | 0.139 | n/a | n/a | n/a | n/a | 24.55x (igraph) |
| subset | 3 | uniform 0.1% | 0.008 | 0.160 | n/a | n/a | n/a | n/a | 20.35x (igraph) |
| subset | 3 | uniform 1.0% | 0.007 | 0.165 | n/a | n/a | n/a | n/a | 24.11x (igraph) |

Build seconds: spiderpandas 2.1, igraph 6.7, networkit 2.1, rustworkx 4.2, scipy 0.6.

### Synthetic power-law graph: 100k nodes, 1M edges (with NetworkX)

Query seconds; igraph super-source setup and networkit setup are excluded here and included in the speedup column. Four decimals, because several queries take about a millisecond.

| workload | k | anchors | spiderpandas | igraph | igraph per-anchor | networkit | scipy | rustworkx | networkx | speedup vs fastest other |
|---|---|---|---|---|---|---|---|---|---|---|
| reach | 2 | hubs 0.1% | 0.0020 | 0.0028 (+0.3 setup) | 0.0034 | 0.0293 | 0.0080 | 0.2037 | 0.0914 | 1.70x (igraph per-anchor) |
| reach | 2 | uniform 0.1% | 0.0014 | 0.0012 (+0.4 setup) | 0.0013 | 0.0303 | 0.0049 | 0.2221 | 0.0290 | 0.89x (igraph per-anchor) |
| reach | 2 | uniform 1.0% | 0.0028 | 0.0062 (+0.4 setup) | 0.0138 | 0.0335 | 0.0137 | 0.2030 | 0.1558 | 4.92x (scipy) |
| reach | 3 | hubs 0.1% | 0.0062 | 0.0123 (+0.3 setup) | 0.0281 | 0.0263 | 0.0183 | 0.2305 | 0.2047 | 2.97x (scipy) |
| reach | 3 | uniform 0.1% | 0.0033 | 0.0054 (+0.3 setup) | 0.0108 | 0.0278 | 0.0122 | 0.2394 | 0.1633 | 3.25x (igraph per-anchor) |
| reach | 3 | uniform 1.0% | 0.0053 | 0.0192 (+0.3 setup) | 0.0869 | 0.0279 | 0.0248 | 0.2135 | 0.3339 | 4.73x (scipy) |
| distance | all | hubs 0.1% | 0.0055 | 0.0373 (+0.2 setup) | n/a | 0.0250 | 0.0257 | 0.1972 | 0.2982 | 4.59x (networkit) |
| distance | all | uniform 0.1% | 0.0064 | 0.0464 (+0.3 setup) | n/a | 0.0381 | 0.0300 | 0.2462 | 0.3728 | 4.69x (scipy) |
| distance | all | uniform 1.0% | 0.0067 | 0.0397 (+0.3 setup) | n/a | 0.0268 | 0.0260 | 0.1935 | 0.3791 | 3.88x (scipy) |
| count | 2 | hubs 0.1% | 0.0020 | 0.0031 | n/a | n/a | n/a | n/a | 0.0124 | 1.57x (igraph) |
| count | 2 | uniform 0.1% | 0.0019 | 0.0016 | n/a | n/a | n/a | n/a | 0.0044 | 0.87x (igraph) |
| count | 2 | uniform 1.0% | 0.0032 | 0.0118 | n/a | n/a | n/a | n/a | 0.0559 | 3.70x (igraph) |
| subset | 3 | hubs 0.1% | 0.0019 | 0.0990 | n/a | n/a | n/a | n/a | 0.3775 | 52.97x (igraph) |
| subset | 3 | uniform 0.1% | 0.0020 | 0.0868 | n/a | n/a | n/a | n/a | 0.3709 | 43.93x (igraph) |
| subset | 3 | uniform 1.0% | 0.0015 | 0.1037 | n/a | n/a | n/a | n/a | 0.4179 | 70.33x (igraph) |

Build seconds: spiderpandas 0.2, igraph 0.5, networkit 0.1, rustworkx 0.3, scipy 0.0, networkx 3.7.

## Real graphs

`benchmarks/bench_real_graphs.py` asks the subset question, "which of these
candidates are within $k$ hops of an anchor?", on real topology, with natural
labels as anchors where the data has them. Every competitor takes its fastest
route, including answering for every node and slicing the candidates out, and
every answer is checked. Raw measurements are in
`benchmarks/results/real_graphs.csv`.

| dataset | graph | anchors | spiderpandas against the fastest other library, geometric mean (range) | configurations won |
|---|---|---|---|---|
| Higgs Twitter followers | 456,631 users, 14.9M directed edges; 157 components, largest 99.9%; branching factor 107.8 | sampled users (no activity file) | **91×** (43–153×) | 6 of 6 |
| LiveJournal friendships | 4,847,571 users, 68.5M directed edges; largest component 99.9%; branching factor 85.8 | sampled users | **36×** (4.5–266×), against igraph and scipy only | 7 of 7 |
| Elliptic Bitcoin | 203,769 transactions, 234,355 edges; largest component 3.9% | 4,545 labeled illicit | **1.9×** (1.5–2.4×) | 3 of 3 |
| GEM energy ownership + GLEIF | 3.5M entities, 419,938 links; largest component 3.7% | 509 sanctioned; 1,310 state-owned | **1.4×** (0.85–2.9×) | 4 of 6 |
| ACTIVSg synthetic grids (10k, 25k, 70k buses) | near-planar, branching factor about 1 | 0.1% and 1% of buses | **1.0×** (0.09–3.9×) | 22 of 36 |

**Where it wins by nearly two orders of magnitude.** The Higgs follower graph is the
shape the planner is built for: one giant component with hubs of up to 51,386
followers. Every other route either expands each candidate's huge $k$-hop
neighborhood (igraph) or searches most of the graph from the anchors
(networkit, scipy, rustworkx); spiderpandas searches from each candidate and
stops at the first anchor, or meets the anchors after one hop.

| anchors | candidates | k | spiderpandas ms | plan | fastest other, ms | speedup |
|---|---|---|---|---|---|---|
| uniform 0.1% (456) | random (1,000) | 2 | 1.61 | bidirectional h=1 | igraph per-anchor union 94.31 | 59.13x |
| uniform 0.1% (456) | random (1,000) | 3 | 1.82 | bidirectional h=1 | networkit reverse BFS 233.90 | 136.64x |
| uniform 1.0% (4,566) | random (1,000) | 2 | 3.31 | candidates h=0 | igraph per-candidate, component-filtered 209.45 | 63.34x |
| uniform 1.0% (4,566) | random (1,000) | 3 | 3.10 | candidates h=0 | networkit reverse BFS 211.29 | 70.73x |
| hubs 0.1% (456) | random (1,000) | 2 | 1.79 | candidates h=0 | igraph per-candidate, component-filtered 202.10 | 112.53x |
| hubs 0.1% (456) | random (1,000) | 3 | 1.69 | candidates h=0 | networkit reverse BFS 221.64 | 137.29x |

Each row is the median of three runs of the current code, in separate processes
(`benchmarks/results/real_graphs_higgs_reruns.csv`). The geometric mean over the
six configurations was 85–93× per run, and single measurements ranged from 43×
to 153×, so read these as about 90×, not as exact ratios. An earlier single run
in `real_graphs.csv` reached 216× on one configuration; that did not repeat.

**LiveJournal: the gap depends on $k$.** SNAP's LiveJournal graph has ten
times Higgs' users and 4.6 times its edges, with a similar shape: one giant
component and a branching factor of 85.8. It was compared against igraph and
scipy only. On Higgs, networkit, where it was the fastest competitor, was
5–23% faster than the better of igraph and scipy, so leaving it out changes
little. At
$k=2$, igraph's per-candidate neighborhoods are still small, and spiderpandas
leads by 4.5–22×. At $k=3$, the fastest competitor is scipy's depth-limited
Dijkstra from the anchors, which reads most of the graph and takes 2.3–2.6 s
per query, and spiderpandas leads by 224–266×.

| anchors | k | exposed | spiderpandas ms | prepared ms | fastest other, ms | speedup | prepared speedup |
|---|---|---|---|---|---|---|---|
| uniform 0.1% (4,847) | 2 | 223 | 6.39 | 0.84 | igraph per-candidate, component-filtered 142.54 | 22.3x | 170x |
| uniform 0.1% (4,847) | 3 | 657 | 9.68 | 1.76 | scipy dijkstra, depth-limited 2,345.72 | 242x | 1,335x |
| uniform 1.0% (48,475) | 2 | 539 | 19.00 | 4.06 | igraph per-candidate 103.05 | 5.4x | 25.4x |
| uniform 1.0% (48,475) | 3 | 812 | 11.40 | 4.57 | scipy dijkstra, depth-limited 2,556.17 | 224x | 559x |
| hubs 0.1% (4,847) | 2 | 424 | 10.62 | 4.77 | igraph per-candidate, component-filtered 107.75 | 10.2x | 22.6x |
| hubs 0.1% (4,847) | 3 | 768 | 9.77 | 7.95 | scipy dijkstra, depth-limited 2,597.99 | 266x | 327x |
| clustered 0.1% (4,847) | 2 | 383 | 20.58 | 6.69 | igraph per-candidate, component-filtered 93.52 | 4.5x | 14.0x |

All configurations use the same 1,000 random candidates. "Prepared" is a
query on an anchor set prepared once with `Graph.prepare_anchors`. The eighth
configuration, clustered anchors at $k=3$, did not finish. igraph's per-anchor
route builds a 3-hop neighborhood list for each of the 4,847 anchors, which
exceeded the machine's 25 GB, and the run was stopped. The measurements in
`benchmarks/results/real_graphs_livejournal.csv` were recovered from the
run's log, because the script writes its CSV only when it finishes.

**LiveJournal: cost does not grow with $k$.** `benchmarks/bench_k_sweep.py`
times spiderpandas, igraph and scipy for $k$ from 1 to 8, on the same
candidates and uniform anchors as the table above, plus a clustered set and a
set of only 10 users. A query that takes a few milliseconds moves by a
millisecond from run to run, which would swing a ratio by 20–40%, so every
route is timed over repeated warm runs and reported as its median with the
interquartile range: 30 runs for spiderpandas, and for the alternatives as
many as fit in about 20 s, at least 3 unless they pass 60 s together. Ratios divide medians from the same
run; the range beside each pairs the quartiles (the alternative's lower
quartile over spiderpandas' upper, and the reverse). igraph is shown by the
faster of its two routes; a route is abandoned once a run passes 60 s and is
not run at larger $k$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/k_sweep_livejournal_dark.svg">
  <img src="img/k_sweep_livejournal.svg" alt="Three columns, one per anchor set, against the hop limit k from 1 to 8 on LiveJournal. Top row, median query time on a log scale: spiderpandas stays between 1.2 and 11 ms at every k, while igraph climbs past 60 seconds and scipy rises to 2 to 4 seconds; at k = 8 spiderpandas is 325 times faster with 4,847 uniform anchors, 187 times with 4,847 clustered anchors and 542 times with 10 anchors. Bottom row, candidates exposed: all three sets level off at 858 to 860 of 1,000.">
</picture>

`benchmarks/plot_k_sweep.py` draws the plot from
`benchmarks/results/k_sweep_livejournal_competitors_all_k.csv`.

4,847 anchors, uniform:

| k | exposed | spiderpandas, median (IQR) | fastest alternative, median | spiderpandas faster by (quartile range) |
|---|---|---|---|---|
| 1 | 19 | 5.0 ms (4.1–5.6) | igraph per-candidate 34.9 ms | 7× (5–9×) |
| 2 | 223 | 6.3 ms (5.3–7.4) | igraph per-candidate 149.7 ms | 24× (19–29×) |
| 3 | 657 | 6.6 ms (6.1–7.9) | scipy depth-limited Dijkstra 2.47 s | 375× (300–413×) |
| 4 | 835 | 8.2 ms (6.8–9.5) | scipy depth-limited Dijkstra 2.91 s | 356× (305–445×) |
| 5 | 853 | 6.6 ms (6.4–7.4) | scipy depth-limited Dijkstra 3.35 s | 511× (401–577×) |
| 6 | 860 | 10.9 ms (10.1–11.7) | scipy depth-limited Dijkstra 3.21 s | 295× (271–348×) |
| 7 | 860 | 6.7 ms (6.1–7.5) | scipy depth-limited Dijkstra 3.20 s | 475× (397–558×) |
| 8 | 860 | 9.4 ms (7.2–10.0) | scipy depth-limited Dijkstra 3.05 s | 325× (303–431×) |

4,847 anchors, clustered:

| k | exposed | spiderpandas, median (IQR) | fastest alternative, median | spiderpandas faster by (quartile range) |
|---|---|---|---|---|
| 1 | 36 | 3.8 ms (3.6–4.2) | igraph per-candidate 10.5 ms | 3× (2–3×) |
| 2 | 307 | 9.3 ms (8.7–10.4) | igraph per-candidate 108.3 ms | 12× (10–13×) |
| 3 | 722 | 9.8 ms (8.3–11.5) | scipy depth-limited Dijkstra 2.79 s | 285× (240–362×) |
| 4 | 839 | 6.0 ms (5.6–6.6) | scipy depth-limited Dijkstra 2.12 s | 350× (314–385×) |
| 5 | 854 | 5.8 ms (5.6–6.6) | scipy depth-limited Dijkstra 2.06 s | 357× (308–373×) |
| 6 | 857 | 6.1 ms (5.6–6.6) | scipy depth-limited Dijkstra 2.12 s | 351× (310–403×) |
| 7 | 858 | 6.0 ms (5.5–6.8) | scipy depth-limited Dijkstra 2.12 s | 355× (306–415×) |
| 8 | 859 | 11.3 ms (9.0–13.5) | scipy depth-limited Dijkstra 2.12 s | 187× (151–254×) |

10 anchors:

| k | exposed | spiderpandas, median (IQR) | fastest alternative, median | spiderpandas faster by (quartile range) |
|---|---|---|---|---|
| 1 | 0 | 1.3 ms (1.2–1.4) | igraph per-anchor union 4.1 ms | 3× (3–4×) |
| 2 | 2 | 1.2 ms (1.2–1.3) | igraph per-anchor union 4.8 ms | 4× (4–4×) |
| 3 | 47 | 2.4 ms (2.1–2.6) | igraph per-anchor union 25.6 ms | 11× (10–13×) |
| 4 | 339 | 5.8 ms (5.5–6.3) | scipy depth-limited Dijkstra 977.3 ms | 167× (151–211×) |
| 5 | 729 | 8.9 ms (8.7–10.7) | scipy depth-limited Dijkstra 2.64 s | 297× (241–330×) |
| 6 | 839 | 9.7 ms (8.8–11.3) | scipy depth-limited Dijkstra 3.00 s | 310× (255–346×) |
| 7 | 855 | 10.1 ms (7.6–11.3) | scipy depth-limited Dijkstra 3.21 s | 318× (276–439×) |
| 8 | 858 | 7.0 ms (6.3–8.5) | scipy depth-limited Dijkstra 3.77 s | 542× (366–674×) |

- **spiderpandas' median stays between 1.2 and 11.3 ms from $k=1$ to 8**
  for every anchor set, including 10 anchors, where few candidates find one
  early. The planner searches at most two hops from the anchors, and the
  region it labels is large enough that each candidate's search meets it
  within a few hops and stops there.
- **The fastest alternative is not flat.** It is igraph at small $k$, whose
  per-candidate or per-anchor neighborhoods are still small there, and scipy
  from $k=3$ or 4, whose search from the anchors then reads most of the
  graph. From $k=1$ to 8 it grows from 35 ms to 3.1 s (uniform), 10 ms to
  2.1 s (clustered) and 4 ms to 3.8 s (10 anchors). spiderpandas' lead grows
  with it: 3–7× at $k=1$, and 167–542× from $k=4$ on.
- **igraph's routes give out.** Its per-anchor route passed 60 s at $k=4$
  with 4,847 anchors; its per-candidate route passed 60 s at $k=5$ in every
  set.
- **With 4,847 anchors, spiderpandas at $k=8$ is faster than every
  alternative at $k=2$:** 9.4 ms against 150 ms (uniform) and 11.3 ms against
  108 ms (clustered). With 10 anchors it is not: igraph answers $k=2$ in
  4.8 ms, against 7.0 ms for spiderpandas at $k=8$.
- **The question does not become trivial.** Exposure levels off at 858–860
  of the 1,000 candidates, so about 14% reach no anchor at any depth, and
  each of those searches has to run to its limit.
- **Runs at one $k$ share their noise.** The 30 runs at each $k$ run back to
  back, so a slow stretch of the machine moves all of them: spiderpandas'
  medians of 10.9 ms (uniform, $k=6$) and 11.3 ms (clustered, $k=8$) sit
  between neighbors near 6–7 ms. The interquartile range shows the spread
  within a stretch, not between them.
- **A prepared anchor set is not always faster.** Prepared queries take
  0.4–1.1 ms with 4,847 anchors, but with 10 anchors at $k\ge5$ they take
  13.7–16.5 ms, more than `has_within`'s 7.0–10.1 ms. The cause is not yet
  known.

Batching changes igraph's times on a graph this size: each `neighborhood()`
call has a fixed cost, and splitting 1,000 candidates into 20 calls tripled
the per-candidate time at $k=2$ (448 ms against 150 ms in one call). The
script therefore makes one call for shallow searches and batches only deep
ones, which need it to stay within memory and to give up at the cutoff.

The absolute times differ between harnesses: `bench_prevalence.py`, with its
own draws of anchors and candidates, measures 4.5 ms for uniform 0.1% at
$k=2$, and 6.1 ms against 19.0 ms in the comparison run above for uniform 1%
at $k=2$. The difference is not yet explained.

On the comparison run, building igraph's graph took 133 s and scipy's 16 s,
and labeling weakly connected components took 1.4 s in spiderpandas and
8.8 s in igraph. Its one-off `prepare_anchors` times, 12 ms to 6.8 s
depending on the anchor set, are not reported. Their spread is not yet
explained, and `bench_prevalence.py` measures preparation, including the
first query, at 22–49 ms.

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

### LiveJournal: subset queries at 1 and 16 threads, with GraphBLAS

`benchmarks/bench_subset_threads.py` asks which of 1,000, 10,000 or 100,000
random LiveJournal users reach an anchor within $k$ hops, with uniform anchors
at 0.1%, 1% and 10% of users, and times every route in one session on the
same five candidate sets per size (fresh sets, so no query can reuse an
earlier answer). Every route's answers equal SciPy's for every candidate.

- **spiderpandas `has_within`** through the public API, which includes
  planning and building the pandas result, at `compute.threads` 1 and 16.
- **SuiteSparse:GraphBLAS** 9.4.5 through python-graphblas, which has no way
  to search from a subset, so it runs a breadth-first search from every
  anchor at once to depth $k$ and reads the candidates' entries. It pushes
  from small frontiers (matrix held by column) and pulls over the unreached
  rows once the frontier is large (masked product, matrix held by row), with
  the best of three switch points per configuration, and is timed for the
  search alone, at 1 and 16 threads.
- **SciPy** depth-limited Dijkstra from the anchors, single-threaded.

GraphBLAS and SciPy answer for every node, so their times do not depend on the
number of candidates. Times in ms:

| anchors | $k$ | candidates | spiderpandas, 1 thread | spiderpandas, 16 threads | GraphBLAS, 1 thread | GraphBLAS, 16 threads | SciPy |
|---|---|---|---|---|---|---|---|
| 0.1% | 2 | 1,000 | 13.1 | **9.9** | 298 | 90 | 1,541 |
| 0.1% | 2 | 10,000 | **13.5** | 24.6 | 298 | 90 | 1,541 |
| 0.1% | 2 | 100,000 | 65.5 | **46.2** | 298 | 90 | 1,541 |
| 0.1% | 3 | 1,000 | **9.7** | 10.0 | 425 | 83 | 2,446 |
| 0.1% | 3 | 10,000 | **21.1** | 24.5 | 425 | 83 | 2,446 |
| 0.1% | 3 | 100,000 | 109.8 | **48.1** | 425 | 83 | 2,446 |
| 1% | 2 | 1,000 | **13.2** | 22.2 | 296 | 72 | 2,350 |
| 1% | 2 | 10,000 | 35.6 | **27.8** | 296 | 72 | 2,350 |
| 1% | 2 | 100,000 | **56.1** | 58.4 | 296 | 72 | 2,350 |
| 1% | 3 | 1,000 | **13.1** | 19.3 | 391 | 73 | 2,812 |
| 1% | 3 | 10,000 | 38.1 | **22.0** | 391 | 73 | 2,812 |
| 1% | 3 | 100,000 | 75.6 | **59.9** | 391 | 73 | 2,812 |
| 10% | 2 | 1,000 | **32.3** | 34.6 | 302 | 89 | 2,887 |
| 10% | 2 | 10,000 | **47.1** | 52.7 | 302 | 89 | 2,887 |
| 10% | 2 | 100,000 | 104.5 | **71.6** | 302 | 89 | 2,887 |
| 10% | 3 | 1,000 | 35.5 | **32.9** | 185 | 107 | 3,507 |
| 10% | 3 | 10,000 | 46.1 | **43.6** | 185 | 107 | 3,507 |
| 10% | 3 | 100,000 | 80.8 | **80.4** | 185 | 107 | 3,507 |

- **Up to 10,000 candidates, one spiderpandas thread beats GraphBLAS on 16
  threads** in every configuration, by 1.9–8.6×; against GraphBLAS on one
  thread it is 4–44× faster and against SciPy 61–252×.
- **At 100,000 candidates,** one spiderpandas thread against 16-thread
  GraphBLAS is mixed (56–110 against 72–107 ms); at 16 threads spiderpandas
  is 1.1–1.9× faster in all six configurations.
- **Threads do not help up to 10,000 candidates.** Most of such a query is
  fixed cost: reading the anchors, planning, building the result. About half
  of those configurations are slower at 16 threads.

**Prepared anchor sets** (`Graph.prepare_anchors`, prepared once per anchor
set; preparing plus a first query took 45–96 ms, apart from 1.6 s for the
first ever, which compiles the kernels) answered the 100,000-candidate sets in
24–136 ms on one thread and 12–25 ms on 16, a 2.0–5.4× gain from threads, and
the smaller sets in 1–17 ms either way. These are not compared with GraphBLAS
above: with the anchors fixed, a GraphBLAS user would also search once and
answer every later batch by lookup. That route, and spiderpandas' own
precompute-to-depth-$k$, are still to be added.

**What this does not settle.** GraphBLAS' loop over search levels runs in
Python; the same loop on a 10-node graph takes 0.2 ms, so interpreter
overhead is not what separates the two. It is not LAGraph's C breadth-first
search, though, whose direction switch is tuned differently and which is
single-source, so a multi-source comparison needs a C harness or a graph
copy with a virtual source. GraphBLAS could also search from the candidates'
side, expanding one row per candidate in a sparse matrix product; that cannot
stop early and is expected to be slower at these depths, but it is not
measured. Timings come from one laptop whose absolute speed varied up to
1.6× between sessions, which is why every route here runs in one session.

## Agent memory graph: ConceptNet

The question an embodied agent's memory asks is "which of these objects are
within $k$ hops of a hazard?", on a commonsense graph with millions of edges
that is hub-heavy and changing. `benchmarks/bench_memory_graph.py` asks it on
ConceptNet 5.7's English subgraph and adds three things the comparisons above
lack: semantic anchors, hand-written compiled baselines, and update cost.
Raw measurements are in `benchmarks/results/memory_graph_conceptnet_*.csv`;
`benchmarks/summarize_memory_graph.py` computes the ratios below.

**Data.** English-to-English assertions with the part-of-speech suffix dropped
(`/c/en/knife/n/...` becomes `/c/en/knife`), `ExternalURL` removed. Two
graphs: undirected (each assertion in both directions), with 1,165,110 nodes,
about 2.85M distinct edges and a branching factor of 279, and directed
(source to target), with 2.98M edges and a branching factor of 48. Anchors are
698 hazards: concepts with a `HasProperty` edge to dangerous, harmful, toxic,
flammable, sharp and similar, an `IsA` edge to weapon, poison or hazard, or a
`Causes` edge to injury, death, burn or fire, plus those words. They are 0.06%
of nodes and 1.2% of edges (1.3% directed). The word lists are in the script,
chosen by the author, not taken from an external benchmark. Candidates are
824 household objects (`AtLocation` a kitchen, bedroom, garage, ...), a
1,000-object sample of the 9,794 objects with any `AtLocation` edge, all
9,794 of them, and 1,000 random nodes. Sampled anchor sets of the same size
(uniform, hubs) run beside the semantic ones as controls. $k$ is 1 to 4.

**The question saturates quickly.** On the undirected graph, the share of
candidates within $k$ hops of a hazard is:

| candidates | $k=1$ | $k=2$ | $k=3$ | $k=4$ |
|---|---|---|---|---|
| household objects (824) | 38% | 100% | 100% | 100% |
| objects with an `AtLocation` edge (9,794) | 22% | 94% | 99.5% | 99.5% |
| random nodes (1,000) | 3.7% | 50% | 87% | 94% |

Directed, the shares are lower (household 29%, 94%, 100%, 100%; random 2%,
29%, 61%, 73%) but the pattern is the same. At $k\ge 2$ most household objects
are "exposed", so a result at that depth carries little information; $k=1$
is the discriminating query.

**Against hand-written compiled searches, spiderpandas loses.** Every split of
the family in `theory.md` §6 is written as a separate numba routine with no
planner and no pandas, single-threaded, checked against spiderpandas'
answers: `hand h=0` searches from each candidate, `hand h=k` from the anchors
(push only), and `hand h=j` in between. The fastest of them in hindsight is
the bar.

| | undirected, 48 configurations | directed, 48 configurations |
|---|---|---|
| spiderpandas time over the best hand split, geometric mean (range) | 1.56× (0.80–2.40) | 1.90× (1.15–3.85) |
| configurations where spiderpandas is faster | 3 | 0 |
| semantic anchors only, geometric mean (range) | 1.66× (1.24–2.13) | 1.98× (1.55–2.38) |
| `prepare_anchors` query over hand-prepared labels, geometric mean (range) | 3.4× (0.68–16) | 3.9× (1.1–11) |
| best hand split in hindsight | h=0 in 20, h=1 in 28 | h=0 in 17, h=1 in 29, h=2 in 2 |

The planner chooses $h=0$ or $h=1$ almost everywhere, as the best hand split
turns out to be, so the loss is not the choice of plan. A spiderpandas
query takes 0.5–3.6 ms; the best hand split takes 0.4–2.0 ms, and with its
labels computed once it takes 0.10–0.27 ms against 0.11–2.5 ms for a prepared
spiderpandas query. The difference is fixed cost per call: resolving the
selection, planning, and building a pandas result, which the hand-written
routines, returning a bare array, do not pay. This is the same effect as the
1M-edge synthetic graph above, now on a graph with 2.85M edges where the
search itself is a millisecond. The hand-written routines are about 50 lines
of numba, written by the author of the library, so they may be tuned more
carefully than the baselines of a reader who does not know §6.

Against the pure strategies spiderpandas does win: compiled per-candidate
search is 30× slower in the configurations where sampled anchors are uniform
and every object is a candidate (67–106 ms against 3 ms), and a compiled
push-only search from the anchors reads 20–130 ms at $k\ge 2$. A planner
earns that when the user would otherwise have to pick one side by hand; a
user who knows to write both has little to gain.

**Against other libraries, the margins are large but the baselines are weak.**
Over all 96 configurations, geometric mean of the other route's time over
spiderpandas', on igraph's per-candidate `neighborhood` (batches of 100
candidates, stopped after 60 s; $k\le 3$) and scipy's depth-limited Dijkstra
from the anchors:

| | undirected | directed |
|---|---|---|
| igraph per-candidate | 305× (4.7–28,500×; 3 of 36 stopped at 60 s) | 102× (4.2–8,600×) |
| scipy depth-limited Dijkstra | 93× (16–345×) | 52× (10–195×) |

Neither is what a careful user would choose for this query, which is why the
hand-written comparison above, not this one, is the figure to quote. igraph's
per-candidate route is slow here because the branching factor makes each
$k$-hop ball large: 15–31 s for 1,000 candidates at $k=3$.

**An embedded graph database is three to four orders of magnitude slower.**
Kuzu 0.11.3, loaded from CSV in 11 s and run on one thread with its
BFS-based `SHORTEST` recursive joins, formulated both from the candidates and
from the anchors (`benchmarks/bench_kuzu_memory.py`, on a bundle written by
`bench_memory_graph.py --export`; log in
`benchmarks/results/memory_graph_kuzu.log`). Every answer matches
spiderpandas'. Times in seconds, one run on the undirected graph with the 698
hazards as anchors:

| candidates | $k$ | Kuzu, from candidates | Kuzu, from anchors | spiderpandas (same configuration) |
|---|---|---|---|---|
| household objects (824) | 2 | 17.9 | 8.7 | 0.002 |
| household objects (824) | 3 | 44.3 | 26.7 | 0.002 |
| 1,000 random nodes | 2 | 5.5 | 14.7 | 0.002 |
| 1,000 random nodes | 3 | 23.4 | 34.6 | 0.002 |

At $k=4$ both formulations passed the 60 s limit. The random candidates in
that run were drawn before the final candidate sets of `bench_memory_graph.py`
were fixed, so they are a different 1,000 nodes from the ones in the CSVs; the
household set is identical. These are times for a query shape Kuzu was not
tuned for, on a single thread, and a graph database also gives
transactions, updates and a query language. They show only that a general
recursive-join engine is not a substitute for a purpose-built search here.

**Updates: a changed graph is a rebuild, and the rebuild is slow with string
ids.** spiderpandas has no incremental update. One cycle on the undirected
graph, with the 698 hazards as anchors, 1,000 candidates and $k=3$, adds a
batch of new edges (random sources, targets in proportion to degree) and asks
the query once:

| batch of new edges | spiderpandas rebuild + first query (warm query) | hand-rolled CSR rebuild + best split | igraph `add_edges` + per-candidate query |
|---|---|---|---|
| 1 | 3.06 s + 86 ms (3.6 ms) | 0.29 s + 1.2 ms | 1.23 s + 14.8 s |
| 100 | 3.17 s + 103 ms (2.2 ms) | 0.23 s + 0.9 ms | 1.20 s + 14.9 s |
| 10,000 | 3.12 s + 100 ms (2.1 ms) | 0.24 s + 0.9 ms | 1.29 s + 15.0 s |
| 100,000 | 3.30 s + 90 ms (2.4 ms) | 0.30 s + 1.1 ms | 1.35 s + 15.1 s |

The cost does not depend on the batch, because every update rebuilds from
all 5.7M entries. `benchmarks/profile_rebuild.py` shows where 3.07 s goes:
2.0 s in the pandas hash lookup that maps 11.4M string endpoints to node
positions, and 0.4 s in the null check on the same columns. The same graph
from integer ids takes 0.40 s, and skipping the statistics (`compute_stats=False`)
saves 0.09 s. The first query after a rebuild takes 86–103 ms against 2–4 ms
warm, most likely because per-graph state such as the component labels
(`theory.md` §6) is computed on first use; this was not isolated. igraph's `add_edges` takes 1.2–1.35 s however few edges it adds,
since it rebuilds its index, and its per-candidate query then takes 15 s.

Against igraph a spiderpandas cycle is 5× faster (3.2 s against 16 s).
Against a hand-rolled CSR rebuild it loses on both parts, and there is no
number of queries per update at which a rebuild pays for itself, since the
hand-rolled query is also faster. Changing which nodes are anchors costs
nothing in either, since an anchor set is a mask. A workload that updates the
graph after every observation is out of reach; one that batches updates every
few seconds is not, and most of its cost would disappear if the node-id map
were kept between rebuilds so that only new endpoints were looked up.

**What this does and does not settle.**

- On a real hub-heavy graph with semantic anchors, spiderpandas answers a
  1,000-candidate query in 0.5–3.6 ms, but it does not beat a
  hand-written compiled search, and the planner's advantage over the best
  fixed split is not measurable at this size.
- The results on Higgs and LiveJournal (geometric means of 91× and 36×, up
  to 542×) are against igraph, scipy and networkit. The same comparison here
  gives 52–305× on geometric mean, yet a hand-written compiled search matches
  spiderpandas, so on this graph the margin is the cost of the baselines. Higgs
  and LiveJournal have not been re-run against hand-written splits; the
  planner's measured value over the better pure strategy, on the synthetic
  graphs, is 1.4–1.5× (`theory.md` §6).
- It is not a test of graphs with tens of millions of edges, where a
  hand-written search takes tens of milliseconds and a fixed cost of 1 ms
  would not decide the comparison. ConceptNet's English subgraph is 2.85M edges.
- Hazards and household objects are the author's definitions on a general
  commonsense graph, not labels from an embodied-AI benchmark. No public
  benchmark of this query on agent memory was found.
