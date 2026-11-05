# Features for machine learning

**Status:** feature value measured on Elliptic; online serving and
point-in-time training data not measured.

## The question

A fraud, risk or abuse model scores entities. Some of its strongest inputs
are about the graph around the entity: *how many hops to the nearest known
positive? how many known positives within 2 hops? any within 3 hops, following
payments forward or backward?* `Graph.features` builds those columns for
several anchor sets at once.

```python
X = g.features(
    {"illicit_in": known_illicit, "licit_in": known_licit},
    ks=[1, 2, 3],
    counts=True,
    direction="in",
)
# columns: illicit_in_distance, illicit_in_within_1..3, illicit_in_count_1..3,
# and the same for licit_in
```

## What is measured

[`case_study_elliptic.md`](../case_study_elliptic.md): on Elliptic, with part
of the labels revealed as anchors and a gradient-boosted classifier trained on
earlier time steps and tested on later ones, the 28 hop features change
illicit-class PR-AUC as follows (mean over seeds):

| labels revealed | local features | + hop features | all features | + hop features |
|---|---|---|---|---|
| 25% | 0.781 | 0.809 | 0.802 | 0.822 |
| 50% | 0.775 | 0.831 | 0.788 | 0.844 |
| 75% | 0.771 | 0.851 | 0.783 | 0.853 |

The gain grows with the share of labels known. With all features and 25%
revealed, F1 barely moves (0.810 to 0.813). Computing the features takes under
0.2 s for the whole graph. Elliptic is small and sparse (branching factor 1.1),
so spiderpandas' speed advantage there is modest (1.9×); the speed results
come from LiveJournal, the accuracy results from Elliptic, and no single
dataset shows both yet.

## Three ways it is used

1. **Online features at scoring time.** The model needs proximity to known
   positives *now*, for the entity being scored. Subset queries answer that
   for a few entities in milliseconds with no stored state, where graph
   neural network inference per event is expensive to serve.
2. **Training data without leakage.** Graph features leak easily: a row from
   last March must not see labels confirmed or edges added after it.
   Point-in-time correct features compute each row from the graph and labels
   as they were at that row's time. Feature stores do this for tables and
   poorly for graphs; replaying the graph in time order and querying each
   event's snapshot is what spiderpandas with incremental updates would do.
3. **Investigation queues.** Rank unreviewed cases by proximity to recently
   confirmed ones, rerun as confirmations arrive.

## What is missing

- **Incremental updates**, for both online serving and point-in-time
  replay. Without them, a replay rebuilds the graph per time step.
- **Results on record for graph neural networks.**
  `benchmarks/case_study_elliptic_gnn.py` compares these features with GCN
  and GraphSAGE inputs, but its results are not saved.

## How to demonstrate it

Run the replay described on the [crypto anti-money-laundering
page](crypto-aml.md) on a dataset whose edges cross time, computing features
for each batch from the snapshot before it, and report both model quality and
per-batch feature latency, so one demo shows accuracy and speed together.

## Competitors and caveats

Graph neural networks and graph embeddings learn richer signals than hop
counts, but they lag behind new edges and new labels until retrained, and a
new node has no embedding at all. Hop features are a freshness layer next to
them rather than a replacement; [the knowledge-graph page](knowledge-graphs-and-gnns.md)
covers that combination.
