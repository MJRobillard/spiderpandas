# Crypto anti-money-laundering

**Status:** hop features measured on Elliptic; screening latency on a
streaming transaction graph not measured.

## The question

An exchange receives a deposit. Before crediting it, compliance asks: *did
these funds pass through an address tied to a hack, a mixer, ransomware or a
sanctioned wallet within the last $k$ hops?* The same question is asked of
withdrawals (is the destination near illicit addresses?) and periodically of
every customer's wallets as new addresses are flagged. Blockchain analytics
firms such as Chainalysis and Elliptic sell this as their core product.

## The graph

| | |
|---|---|
| nodes | addresses or transactions |
| edges | payments, directed from payer to payee; appended continuously, never deleted |
| anchors | addresses flagged as illicit; the list grows daily as investigations close |
| candidates | the few addresses in each new deposit or withdrawal |
| scale | Bitcoin alone has over a billion addresses; an exchange's working graph is a large, hub-heavy subset |

## Why it fits

Every condition from the [index](README.md) holds: a large, heavy-tailed graph
(exchanges and services are giant hubs), a handful of candidates per event,
and both anchors and edges changing between questions. A cached "exposure
score" per address is stale after the next block and after the next flagged
address; a subset query on the current graph is not.

Direction matters: "funds came from illicit addresses" follows payments
backward from the deposit, so it is `direction="in"`.

```python
import spiderpandas as spd

# payments: src, dst (payer to payee); addresses: id, is_illicit
g = spd.Graph.from_pandas(payments[["src", "dst"]], addresses)

# Which of this block's deposit addresses received funds from an illicit
# address within 3 hops?
exposed = g.has_within("is_illicit", 3, candidates=deposits, direction="in")
hops = g.distance_to("is_illicit", max_hops=6, candidates=deposits, direction="in")
```

## What is measured

- **Model features** ([`case_study_elliptic.md`](../case_study_elliptic.md)).
  On Elliptic, 28 hop features built from revealed labels raise an
  illicit-transaction model's PR-AUC from 0.783–0.802 to 0.822–0.853,
  depending on the share of labels known, and take under 0.2 s for the whole
  graph.
- **Subset latency on a large graph** (LiveJournal, not a payment graph):
  1,000 candidates in about 10 ms single-threaded
  ([`benchmarks.md`](../benchmarks.md)).

Not measured: latency per block on a real transaction graph, and anything
involving updates.

## What is missing

- **Incremental updates**: every block adds edges and addresses.
- **Edge weights or amounts.** Exposure is usually weighted by the share of
  funds traced ("taint"), which is not a hop question. spiderpandas answers
  the reachability screen that precedes it.
- **A dataset whose edges cross time.** Elliptic's do not. Candidates:
  Elliptic++ (Elmougy and Liu, 2023), which adds a wallet-address graph whose
  addresses may recur across time steps (to verify), and the IBM synthetic
  anti-money-laundering transactions (Altman et al., NeurIPS 2023), which are
  timestamped bank transfers with laundering labels.

## How to demonstrate it

Replay a timestamped transaction set in time order: append each batch of
transfers, flag addresses as their labels become known, and screen each new
transfer's endpoints within $k$ hops. Report per-batch latency for
spiderpandas against recomputing with GraphBLAS or igraph after every batch,
and the screening precision against the labels.

## Competitors and caveats

Commercial blockchain analytics run proprietary graph stores with precomputed
risk scores and taint tracing; a library does not replace them. The pitch is
the screening step: fresh reachability for the few addresses in each event,
without maintaining a score for every address.
