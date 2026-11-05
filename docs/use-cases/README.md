# Use cases

spiderpandas answers one kind of question fast: *which of these nodes are
within $k$ hops of a set of anchors?* It is fastest when three things hold,
for the reasons in [`theory.md`](../theory.md):

- **The graph is large, heavy-tailed and well connected**, so neighborhoods
  explode within two or three hops and searching every node is expensive.
- **The question is about a subset of nodes.** One search from the anchors,
  plus short searches from the candidates that stop at the first labeled node,
  touches a small part of the graph. On LiveJournal (69M edges) a
  1,000-candidate query takes about 10 ms on one thread, 1.9–8.6× faster than
  SuiteSparse:GraphBLAS on 16 threads ([`benchmarks.md`](../benchmarks.md)).
- **The anchors or the graph change between questions.** A cached whole-graph
  answer goes stale with every new anchor and every new edge; a subset query
  needs no cache and nothing to invalidate.

Each page below describes one domain with that shape: the question it asks,
what is already measured, what is not, and what spiderpandas still lacks
there.

| use case | question per event | status |
|---|---|---|
| [Crypto anti-money-laundering](crypto-aml.md) | Did this deposit's funds come from illicit addresses within $k$ hops? | Features measured on Elliptic; no streaming data yet |
| [Payments fraud](payments-fraud.md) | Is this payer or payee linked to a known fraud ring through shared devices or transfers? | Not measured |
| [Sanctions and ownership screening](sanctions-screening.md) | Is this counterparty within $k$ ownership links of a sanctioned entity? | Measured on GLEIF and OpenSanctions |
| [Trust and safety](trust-and-safety.md) | Is this new account part of a known bot or spam network? | Not measured |
| [Security: lateral movement](security-lateral-movement.md) | Is this host within $k$ logins of a compromised one? | Not measured |
| [Features for machine learning](ml-features.md) | How close is this entity to known positives, as model inputs? | Measured on Elliptic |
| [Knowledge graphs and graph neural networks](knowledge-graphs-and-gnns.md) | Which entities connect the question to the answer within $k$ relations? | Not measured |

## What every use case needs that spiderpandas does not have yet

- **Incremental updates.** Graphs are built once by `Graph.from_pandas`;
  adding an edge means rebuilding, about 5 s on LiveJournal. The planned design
  keeps the large adjacency arrays fixed, appends new edges to a small side
  table and deletions to a bitmap, has every search read all three, and merges
  them in the background. Insertions only shorten distances, so prepared
  anchor sets can be updated locally; deletions invalidate them.
- **Typed edges.** Knowledge graphs, ownership data and security logs have
  several relations, and questions name some of them ("through ownership, not
  through shared addresses"). spiderpandas knows only edge direction.
- **A streaming benchmark.** Every claim about changing graphs above is
  reasoned, not measured. Elliptic cannot show it: none of its payment flows
  crosses a time step, so new transactions never reach earlier labels
  ([`case_study_elliptic.md`](../case_study_elliptic.md)). Datasets with
  timestamped edges that cross time are named on each page.

## The competitor to name in every pitch

Research systems for dynamic graphs (RisGraph, Aspen, GraphOne) keep the
answer for one fixed set of sources up to date as edges are inserted, at
microseconds per edge. With fixed anchors and insertions only, that beats
recomputing anything, spiderpandas included. The case for spiderpandas is the
combination: anchors that change as well as edges, questions about subsets,
no index to maintain, and a pandas interface.
