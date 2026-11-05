# spiderpandas

[![CI](https://github.com/MJRobillard/spiderpandas/actions/workflows/ci.yml/badge.svg)](https://github.com/MJRobillard/spiderpandas/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/MJRobillard/spiderpandas/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-alpha-orange)

**Selectivity-aware hop queries and graph features for data science.**

*Hunt from the prey, not the web.*

Questions like *which accounts lie within two hops of a known fraud account?*
or *how far is every node from the nearest dead node?* are expensive when
answered one candidate at a time, the way a Gremlin traversal runs them. The
nodes those questions are about, the *anchors*, are usually rare, and it is
far cheaper to start from them and expand outward. spiderpandas profiles a
graph's attributes when it is loaded and uses those statistics to choose the
cheaper direction, for single queries and for whole-graph feature columns.

A spider does not search its whole web for a fly. It feels which threads
moved and follows them. spiderpandas works the same way.

## Why it works

Searching outward from a set of anchors $S$ scans each edge at most once, regardless of
how many nodes the question is about. Before the search saturates the graph,
the work saved relative to per-candidate traversal is

$$
\frac{W_{\text{per-candidate}}}{W_{\text{from anchors}}}\;\approx\;\frac{m}{\mathrm{vol}_{in}(S)}\;\approx\;\frac{1}{p},
$$

where $m$ is the number of edges, $\mathrm{vol}_{in}(S)$ is the total
in-degree of the anchors, and $p$ is their prevalence. All three are computed at
load time, so the planner knows the expected saving before it runs anything.
For anchors covering 0.5% of a 10M-edge graph, the estimate is about 200×.

[`docs/theory.md`](https://github.com/MJRobillard/spiderpandas/blob/main/docs/theory.md) gives the derivation, the effect of
heavy-tailed degrees, bidirectional search, and how the same plan maps onto
index lookups in graph databases such as Amazon Neptune.

## Installation

```bash
pip install spiderpandas           # numpy engine
pip install "spiderpandas[fast]"   # adds the compiled numba engine
```

## Quickstart

```python
import pandas as pd
import spiderpandas as spd

edges = pd.DataFrame(
    {
        "src": ["Francis", "Reese", "Malcolm", "Dewey"],
        "dst": ["Reese", "Malcolm", "Dewey", "Jamie"],
    }
)
nodes = pd.DataFrame(
    {
        "id": ["Francis", "Reese", "Malcolm", "Dewey", "Jamie"],
        "in_trouble": [True, True, False, False, False],
    }
)

g = spd.Graph.from_pandas(edges, nodes)  # Malcolm is, of course, in the middle

# Select nodes the way you would in pandas: all four forms are equivalent.
g.members("in_trouble")  # query string, as in DataFrame.eval
g.members(g.nodes.in_trouble)  # boolean Series indexed by node id
g.members(spd.cls(in_trouble=True))  # reusable class predicate
g.members([True, True, False, False, False])  # positional mask

g.stats.classes  # size and edge volume of every attribute value
g.class_stats("in_trouble")  # count, prevalence, vol_out, vol_in
g.degree("in")  # Series indexed by node id

# Hop queries: one search outward from the anchors answers every node.
# Trouble rolls downhill: with direction="in", Malcolm is 1 hop away, Jamie 3.
g.distance_to("in_trouble", direction="in")  # <NA> where no anchor reaches
g.has_within("in_trouble", 2, direction="in")  # is an anchor within 2 hops?
g.features({"trouble": "in_trouble"}, ks=[1, 2, 3], direction="in")  # model-ready columns

# Exposure: how many distinct anchors are within 2 hops, and walks of exactly 2 hops.
g.count_within("in_trouble", 2, direction="in")
g.count_walks("in_trouble", 2, direction="in")
g.features({"trouble": "in_trouble"}, ks=[1, 2], counts=True, direction="in")

# Ask about some nodes only; the planner picks how to search.
g.has_within("in_trouble", 2, candidates="index == 'Jamie'", direction="in")
print(g.explain("in_trouble", 2, candidates="index == 'Jamie'", direction="in"))
```

`direction="out"` (the default) asks whether a node can reach an anchor along
its out-edges; `"in"` asks whether an anchor can reach the node; `"both"`
ignores direction.

A query planner chooses how to answer each query: one search outward from the
anchors, one search from each candidate, or a bidirectional mix. It estimates
the cost of each from load-time statistics and the exact degrees of the nodes
involved. `g.explain(...)` prints the options and the choice, every result
carries its plan in `result.attrs["plan"]`, and `strategy=` overrides it.

When the anchors are a label you are trying to predict, build features from
training labels only, so the test set does not leak into training.

## Performance

Install the compiled engine for the fastest searches:

```bash
pip install "spiderpandas[fast]"
```

With it installed, searches run on compiled numba kernels automatically.
Choose an engine explicitly with `spd.set_option("compute.engine", "numpy")`,
a temporary `spd.option_context(...)`, or `engine=` on any query. An
experimental `rust` engine is opt-in; its `spider_rust` package is not published
yet.

On a 10M-edge graph, with both strategies compiled and single-threaded,
answering "is an anchor within 2 hops?" for every node by searching from the
anchors is about 50x faster than one search per node when 1% of nodes are
anchors, and about 250x faster at 0.1%. Common anchors no longer reverse that
for whole-graph queries: on LiveJournal, reach within 3 hops of every node from
the anchors stayed ahead of per-node search up to 50% of the edges. Choosing
among these strategies and bidirectional mixes per query, the planner is on average
7-9x faster than always searching from the anchors across 36 benchmark
configurations. See [`docs/theory.md`](https://github.com/MJRobillard/spiderpandas/blob/main/docs/theory.md),
`benchmarks/bench_direction.py` and `benchmarks/bench_planner.py`.

Against other Python graph libraries, on the same queries with every answer
checked for agreement, spiderpandas is 1.1-4.8x faster than the fastest of
igraph, networkit and rustworkx on whole-graph queries over a 10M-edge graph,
and about 15x faster when asking about a subset of nodes. On a 1M-edge graph,
NetworkX is 3-13x slower on counts, 21-65x on reach and 106-340x on subsets. Methodology, every table, and the cases where spiderpandas loses are in
[`docs/benchmarks.md`](https://github.com/MJRobillard/spiderpandas/blob/main/docs/benchmarks.md).

On the Elliptic Bitcoin dataset, adding 28 hop features built from known
labels raises an illicit-transaction model's PR-AUC from 0.788 to 0.844 when
half the labels are known, and the features take under a second to compute;
see [`docs/case_study_elliptic.md`](https://github.com/MJRobillard/spiderpandas/blob/main/docs/case_study_elliptic.md).

Where subset queries on large, changing graphs fit, from fraud and sanctions
screening to features for machine-learning models, and what is measured and
missing for each, is in [`docs/use-cases/`](https://github.com/MJRobillard/spiderpandas/blob/main/docs/use-cases/README.md).

### Benchmark quickstart

To compare spiderpandas against igraph and scipy on SNAP's LiveJournal graph
(4.8M users, 69M edges), clone the repository and run:

```bash
uv sync --extra fast --group bench

mkdir -p data/livejournal
curl -L -o data/livejournal/soc-LiveJournal1.txt.gz \
    https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz

# Subset queries: which of 1,000 candidates are within 2 or 3 hops of an anchor?
uv run python benchmarks/bench_real_graphs.py \
    --livejournal data/livejournal/soc-LiveJournal1.txt.gz \
    --csv benchmarks/results/real_graphs_livejournal.csv

# Whole-graph queries: reach, distance and counts for every node.
uv run python benchmarks/bench_libraries.py --no-synthetic \
    --edge-list data/livejournal/soc-LiveJournal1.txt.gz
```

Every competitor's answers are checked against spiderpandas'. Both scripts
compare against igraph and scipy by default. Pick others with `--libraries`
(for example `--libraries igraph networkit`), or use `--libraries all` to add
networkit, rustworkx and NetworkX. NetworkX is skipped on graphs over 6M edges;
raise `--networkx-max-edges` to include it.
`bench_real_graphs.py` also takes `--higgs`, `--elliptic`, `--activsg` and
other real datasets (see its docstring for where to download each), and
`bench_libraries.py` with no arguments runs a 10M-edge synthetic graph.

## Roadmap

- [x] Graph loading, id mapping, sparse adjacency, load-time class statistics
- [x] Multi-source search: `distance_to`, `has_within`, whole-graph `features`
- [x] Candidate queries with a cost-based bidirectional planner and `explain()`
- [x] Distinct and walk counts: `count_within`, `count_walks`, feature counts
- [x] Benchmarks against igraph, networkit, rustworkx, NetworkX and GraphBLAS
- [ ] First PyPI release
- [ ] v0.2: Amazon Neptune / Gremlin backend, GraphBLAS backend

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/MJRobillard/spiderpandas/blob/main/CONTRIBUTING.md) for the
development setup and the testing contract every query strategy must meet.

## Citation

If you use spiderpandas in research, please cite it using the metadata in
[CITATION.cff](https://github.com/MJRobillard/spiderpandas/blob/main/CITATION.cff).

## License

[MIT](https://github.com/MJRobillard/spiderpandas/blob/main/LICENSE)
