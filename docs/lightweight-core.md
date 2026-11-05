# Draft: a lightweight core for onboard scene graphs

Status: draft. Numbers marked *measured* come from one x86 laptop under WSL2
(single thread, warm medians); nothing here has run on ARM yet.

## Goal

Answer hop queries on a robot-sized scene graph (Hydra's uHumans2 office:
3,532 nodes, 11,012 edges) inside a perception loop whose budget is 200 ms per
keyframe at 5 Hz, from an install small enough to ship on the robot, with the
graph changing at sensor rate.

## Where it stands (measured)

Graph of 3,532 nodes and 11,012 edges, 5 anchors, reach within 3 hops.

| Route | Per query |
|---|---|
| plain Python BFS over adjacency lists, returns a bytearray | 11 µs |
| spiderpandas, numba engine, every node | 165-183 µs |
| spiderpandas, numpy engine, every node | 316 µs |
| rustworkx `digraph_bfs_layers` | 273 µs |
| igraph, virtual super-source | 1,394 µs |
| NetworkX `bfs_layers` | 2,251 µs |

Under cProfile a call spends about 60 µs in the search kernel, about 100 µs
in planning, and about 70 µs building the pandas Series. The search is not the
cost; the wrapper is.

| | spiderpandas | rustworkx | igraph | NetworkX |
|---|---|---|---|---|
| install, package and dependencies | ~360 MB | 7 MB | 14 MB | 11 MB |
| import | 0.74 s | 0.008 s | 0.05 s | 0.16 s |
| first query, empty numba cache | 2.3 s | none | none | none |
| first query, warm numba cache | ~0.4 s | none | none | none |

NumPy alone is 31 MB and 0.15 s to import, so a NumPy-based package cannot get
below that. rustworkx's 7 MB is its own binary: it declares `numpy>=1.16` as a
dependency (so the real install is about 38 MB, the same as the ≤ 40 MB target
below) but does not import NumPy until it needs it, which is how it imports in
8 ms. Matching the 7 MB and 8 ms needs a compiled core that exposes arrays
through the buffer protocol and does not depend on NumPy (see `docs/rust-spike.md` in the `spider_rust` repo).

## Targets to be competitive

| Metric | Now | Target | Reference |
|---|---|---|---|
| Install, package and dependencies | ~360 MB | ≤ 40 MB (NumPy plus the package) | rustworkx 7, igraph 14, NetworkX 11 |
| Import | 0.74 s | ≤ 0.2 s | rustworkx 0.008, igraph 0.05, NetworkX 0.16 |
| First query in a fresh process | 0.4-2.3 s | ≤ 10 ms, no compile | all competitors: none |
| Reach for every node, k = 3, 3.5k nodes | 165 µs | ≤ 60 µs | rustworkx 273 µs, plain Python 11 µs |
| Reach for 100 candidates, same graph | 137-173 µs | ≤ 50 µs | igraph per candidate 176 µs |
| p99 query time inside a 200 ms keyframe | not measured | ≤ 1 ms (0.5% of budget) | Hydra budget 200 ms |
| Apply 100 edge changes, then query | full rebuild | ≤ 1 ms | rustworkx and igraph mutate in place |
| Retained graph memory, large graph | 764 MB (LiveJournal) | ≤ 0.5 × igraph's | igraph 2,168 MB |
| Build peak over retained | 3.9 × | ≤ 2 × | |
| Large-graph speed (LiveJournal reach, every k) | as in `docs/benchmarks.md` | no slower than now | SuiteSparse:GraphBLAS 1.6-3.7× slower single-threaded |
| Answers | oracle-exact | oracle-exact, including after every update sequence | |

Not everything can be won. At this size plain Python is faster than any
library, because five anchors and 3 hops touch a few hundred nodes and it
returns nothing per node. The honest claim is: within a small constant of
plain Python on tiny queries, faster than every graph library on this list, and
unchanged on graphs where plain Python cannot work. The ≤ 60 µs target is the
number that makes that claim true.

## Done so far

**Array queries** (`Graph.has_within_array`, `Graph.distance_to_array`): the
same searches on arrays of internal node numbers, no pandas objects, no
planner, always searching from the anchors. Same 3,532-node graph, 5 anchors,
reach within 3 hops (measured, median of 2,000 calls):

| Route | every node | 100 candidates |
|---|---|---|
| `has_within` (pandas, planner) | 140 µs | 111 µs |
| `has_within_array`, numba engine | 14 µs | 17 µs |
| `has_within_array`, numpy engine | 76 µs | 78 µs |
| rustworkx `digraph_bfs_layers` | 174 µs | |
| `has_within_array`, rust engine (`spider_rust` graph handle) | 9.5–11 µs | |

The 60 µs target is met with numba (14 µs) and missed by the NumPy engine
(76 µs). The Rust figure is the opt-in `rust` engine's graph handle, measured
in a separate run on the same graph shape, so the rows are not from one
session. Tests in `tests/test_array_api.py` check every engine, all three directions, masks and
positions, and candidates against `has_within` and `distance_to`.

The array queries always search from the anchors, which is exact but not always
cheapest on a large graph with few candidates; `has_within` keeps the planner.

## Scope

1. **Fast path for small graphs** (done, as the array queries above). Below a
   size threshold, skip the planner and search from the anchors directly;
   return NumPy arrays from a core call and build the pandas result only in
   the pandas layer.
2. **NumPy-only core** (about a week). A small CSR class in NumPy replaces
   `scipy.sparse` (50 uses in `graph.py`); pandas is imported only by the
   convenience layer; numba stays an optional extra for large graphs. The NumPy
   engine is already within 2× of numba on this graph size.
3. **Incremental updates** (about a week). Keep an append-only edge buffer and
   tombstones next to the CSR; searches read both; merge when the buffer passes
   a fraction of the edges. Tested by random update sequences against the
   brute-force oracle.
4. **Measure on the target hardware.** Jetson or Raspberry Pi class ARM: every
   row above must be re-measured there before any claim is made.

Rust (the separate `spider_rust` package) is the route to matching rustworkx on install and
import; steps 1-3 are the same design either way.

## Decision rule, fixed before building

Ship steps 1-3 if, on the 3.5k-node graph, reach for every node is at most
60 µs, install is at most 40 MB, import at most 0.2 s, and the large-graph
benchmarks do not slow down. Otherwise the Rust core is the only route to the
install and import rows.
