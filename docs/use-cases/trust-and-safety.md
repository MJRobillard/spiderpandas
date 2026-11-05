# Trust and safety

**Status:** not measured.

## The question

A social platform's integrity team asks, for each new account or each account
that starts a suspicious action: *is it within $k$ hops of a known bot, spam
or coordinated-inauthentic-behavior network?* Networks share followers,
infrastructure (IP ranges, devices, phone numbers) and content, and new
accounts are often created in bursts that attach to existing networks.

## The graph

| | |
|---|---|
| nodes | accounts, plus shared infrastructure as nodes |
| edges | follows, replies, shares, shared infrastructure; millions added per hour |
| anchors | accounts removed for manipulation; updated continuously by enforcement |
| candidates | accounts created or flagged in the last few minutes |
| scale | social follow graphs are the archetype of the large, heavy-tailed graph; LiveJournal, the benchmark graph here, is one |

## Why it fits

This is the use case the benchmarks were run on: a social graph with
69 million edges, rare anchors and 1,000 to 100,000 candidates. Subset queries
there take 10–110 ms single-threaded and 10–80 ms with 16 threads, against
185–425 ms for GraphBLAS on one thread ([`benchmarks.md`](../benchmarks.md)).

```python
removed = g.prepare_anchors("removed_for_manipulation", direction="both")
near_network = removed.has_within(2, candidates=new_accounts)
```

## What is missing

- **Incremental updates** at a much higher rate than the other use cases.
- **Hub caps.** Celebrity accounts link everyone within two hops; screening
  usually ignores edges through very high-degree nodes, which spiderpandas
  cannot do yet.
- **Typed edges**, since a shared device is stronger evidence than a shared
  follow.
- **A labeled dataset with timestamps.** TwiBot-22 (Feng et al., NeurIPS 2022)
  is a large Twitter bot-detection graph with several relation types, though
  without edge timestamps.

## How to demonstrate it

On TwiBot-22, reveal part of the bot labels as anchors, as the Elliptic case
study does, and measure how much hop features within 1–3 relations add to a
bot classifier, and the per-batch latency of screening new accounts.

## Competitors and caveats

Platforms use large-scale graph clustering, embeddings and their own graph
stores. An exposure screen is one signal among many; its value is freshness
for brand-new accounts that have no history or embedding yet.
