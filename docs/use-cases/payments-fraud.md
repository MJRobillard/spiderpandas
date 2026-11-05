# Payments fraud

**Status:** not measured.

## The question

A card payment or peer-to-peer transfer is being authorized, typically within
a budget of tens of milliseconds. Among its risk signals: *are the payer, the
payee, or the device and IP address they use within $k$ hops of a confirmed
fraud ring?* Fraud rings share devices, cards, addresses and mule accounts, so
a new account one or two links from a known ring is far riskier than its own
history suggests.

## The graph

| | |
|---|---|
| nodes | accounts, plus shared identifiers as nodes of their own: devices, cards, IP addresses, phone numbers, postal addresses |
| edges | "account used device", "account paid account", and so on; appended with every event; old links expire after a retention window |
| anchors | accounts confirmed as fraudulent or as mules; updated as disputes and investigations resolve |
| candidates | the two or three accounts and identifiers in the event being authorized |

Shared identifiers make the graph undirected for this purpose
(`direction="both"`), and they create hubs: a public Wi-Fi address or a
popular device model links thousands of accounts. Hubs are where neighborhoods
explode and where a search from every candidate gets expensive, which is the
case spiderpandas handles best.

## Why it fits

A handful of candidates per event, a latency budget, anchors that change
daily and edges that change constantly. The anchors are rare: confirmed fraud
is a small fraction of accounts, the regime where the search from the anchors
or a bidirectional split does little work ([`theory.md`](../theory.md) §5–§6).

```python
watch = g.prepare_anchors("is_confirmed_fraud", direction="both")

# per authorization: the payer, the payee and the device
risk = watch.has_within(2, candidates=pd.Index([payer, payee, device]))
```

A prepared anchor set answers later queries without redoing the anchors'
work: 1–17 ms for 1,000 to 10,000 candidates on LiveJournal
([`benchmarks.md`](../benchmarks.md)). It has to be refreshed when the
fraud list changes, and today when the graph changes.

## What is missing

- **Incremental updates**, including expiry: a retention window deletes as
  many links as it adds, which is the hard case for any cached answer and
  needs the deletion bitmap of the planned design.
- **Hub handling for shared identifiers.** A public IP address linking
  10,000 accounts makes everyone two hops from everyone. Production systems
  cap or drop such identifiers; spiderpandas has no degree cap on searches.
- **A dataset.** Public payment-fraud data with shared identifiers is scarce.
  The IBM synthetic anti-money-laundering transactions (Altman et al., 2023)
  have accounts and banks; PaySim has transfers without devices.

## How to demonstrate it

Build an account–identifier graph from a synthetic generator or the IBM data,
replay events in time order, and measure per-event latency of the screen
against a 30 ms budget, alongside how many confirmed frauds were within 1 or 2
hops of a known ring before they were confirmed.

## Competitors and caveats

Payment processors use in-house graph features computed in streaming
pipelines, graph databases (Neo4j, TigerGraph) or precomputed embeddings. A
precomputed "distance to the nearest ring" per account is the main
alternative; it is cheap to read but stale after every new link and every new
confirmation, and maintaining it under deletions is expensive.
