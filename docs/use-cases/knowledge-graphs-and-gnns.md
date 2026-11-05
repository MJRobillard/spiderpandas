# Knowledge graphs and graph neural networks

**Status:** not measured. This page describes where spiderpandas could fit,
not what it does today.

spiderpandas is not a graph neural network library: it answers reach,
distance and counts with respect to an anchor set, and does not aggregate
neighbors' feature vectors. Around knowledge graphs and graph neural networks
on graphs that change quickly, it could do three jobs.

## 1. Fresh features next to stale embeddings

Knowledge-graph embeddings (TransE and its successors) and graph neural
network embeddings are expensive to retrain, so they lag behind new edges and
new labels, and a new node has none until the next training run. Hop features
("within 2 hops of a sanctioned entity", "3 hops from a confirmed fraud ring")
are computed on the current graph when asked
([`ml-features.md`](ml-features.md)). Used together, the embeddings carry the
learned, slowly changing signal and the hop features carry what changed since.
`benchmarks/case_study_elliptic_gnn.py` was written to compare hop features
with label inputs for GCN and GraphSAGE models; its results are not saved.

## 2. Pruning before a model or a reasoning step

Link prediction in the SEAL family runs a graph neural network on the
subgraph around two endpoints; knowledge-graph question answering looks for
relation paths between a question entity and candidate answers. Both need the
part of the graph that connects the two ends. `Graph.path_nodes` computes
exactly the nodes on some walk of at most $k$ hops from a source set to a
target set: a safe pruning, since every such path stays inside it, and much
smaller than the union of both $k$-hop neighborhoods on hub-heavy graphs.

```python
on_path = g.path_nodes(question_entities, candidate_answers, max_hops=3, direction="both")
subgraph_nodes = on_path[on_path].index
```

Not measured: how it compares with PyTorch Geometric's `k_hop_subgraph` for
these subgraphs.

## 3. Retrieval for language models over a changing knowledge graph

GraphRAG-style systems answer a question by retrieving the facts around the
entities it mentions. When agents or ingestion pipelines keep adding facts,
retrieval has to see the new ones, and often only the part connected to some
class of entity: within 3 relations of the question's entities *and* of
anything sanctioned, or owned by a given parent. That is a subset query on a
changing graph with a changing anchor class.

## What is missing

| gap | why it matters | size |
|---|---|---|
| typed edges | knowledge-graph questions are relation-specific: "via owns or controls, not via mentioned with" | medium: an edge-type array and searches that skip unwanted types |
| subgraph output | a model or a language model needs the nodes and edges, not a yes or a distance | small: `path_nodes` is most of it |
| incremental updates | the "changes quickly" part | medium; see the [index](README.md) |

## Where it does not help

Neighborhood sampling for training graph neural networks takes whole
fixed-size neighborhoods, so there is no early termination to exploit, and
samplers in PyTorch Geometric and DGL already bound the work.

## How to demonstrate it

GLEIF and OpenSanctions (in `data/`) form a small knowledge graph with typed
ownership relations and a sanctions list that changes. "Sanctions exposure
within $k$ ownership relations for newly registered entities" would show
typed edges and updates together once both exist.
