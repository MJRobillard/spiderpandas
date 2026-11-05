# Sanctions and ownership screening

**Status:** measured on GLEIF and OpenSanctions (static snapshot); updates not
measured.

## The question

Before onboarding a counterparty, or when a sanctions list changes, compliance
asks: *is this company owned or controlled, directly or through intermediate
holding companies, by a sanctioned person or entity?* Regulations such as the
US 50% rule make indirect ownership matter, so the question is about paths of
several ownership links, not direct ones.

## The graph

| | |
|---|---|
| nodes | legal entities and people |
| edges | ownership and control relations; changed by filings, mergers and restructurings |
| anchors | sanctioned entities, and optionally state-owned ones; lists change daily |
| candidates | a batch of counterparties: a bank's new customers, a supplier list, a portfolio |

## Why it fits

The anchors change often (new designations) and the candidates are a defined
subset. Ownership graphs have hubs too: holding companies, nominee directors
and registered agents link thousands of entities.

```python
g = spd.Graph.from_pandas(ownership[["owner", "owned"]], entities)

exposed = g.has_within("is_sanctioned", 3, candidates=suppliers, direction="both")
```

`direction="both"` also catches sister companies under a common parent, as the
benchmark below does; `direction="in"` restricts the screen to entities a
sanctioned party owns.

## What is measured

[`benchmarks.md`](../benchmarks.md), "Real graphs": GEM's global energy
ownership tracker joined to GLEIF, with 509 sanctioned and 1,310 state-owned
anchors, screening 27,198 energy companies within 2 to 4 links. spiderpandas
takes 6–8 ms per query, from 0.85× (slightly slower) to 2.9× the fastest other
library. This graph is small enough that igraph's union of per-anchor
neighborhoods is competitive at $k=2$ and 3; spiderpandas pulls ahead as $k$
grows.

## What is missing

- **Typed relations.** Real ownership data distinguishes ownership
  percentages, control, directorships and shared addresses, and screening
  rules name some of them. spiderpandas has one edge type.
- **Ownership thresholds.** The 50% rule aggregates ownership shares along
  paths, which is a weighted computation, not reachability. spiderpandas gives
  the candidate set to which such a rule should then be applied.
- **Incremental updates**, for daily filings.

## How to demonstrate it

Replay GLEIF's relationship records by their registration dates, add
sanctions designations by their listing dates, and screen each day's newly
registered entities. GLEIF and OpenSanctions are already in `data/`.

## Competitors and caveats

Screening vendors (World-Check, Dow Jones, Sayari, OpenSanctions' own API)
precompute ownership chains. Their data, not their graph search, is the hard
part to replicate; spiderpandas fits teams that already hold the ownership
graph and need to rescreen quickly when either the list or the graph changes.
