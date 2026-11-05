# Security: lateral movement

**Status:** not measured.

## The question

During an incident, responders know some compromised hosts and credentials.
They ask: *which other hosts are within $k$ logins of a compromised one?*, and
for every new authentication event: *does this login come from within $k$
hops of a compromised host?* Attackers move laterally by reusing credentials
from one machine on the next, so exposure spreads along authentication edges.

## The graph

| | |
|---|---|
| nodes | hosts and user accounts |
| edges | authentications (user on source host to destination host) and network flows; very high rate |
| anchors | hosts and accounts confirmed compromised; grows as the investigation proceeds |
| candidates | hosts named in new alerts, or the hosts of a critical asset group |

Attack-path tools such as BloodHound model the same graph statically, from
directory permissions rather than observed logins.

## Why it fits

Rare anchors, a subset of candidates and anchors that change by the minute
during an incident. Domain controllers and file servers are hubs that every
user touches.

```python
reachable = g.has_within("is_compromised", 3, candidates=crown_jewels, direction="in")
```

`direction="in"` asks whether an attacker on a compromised host could reach
the candidate by following logins forward from it.

## What is missing

- **Deletions as well as insertions.** Sessions expire, so a sliding window
  deletes as many edges as it adds. This is the hardest update pattern for
  every approach, including the planned side-table design, whose deletion
  bitmap would grow until the next merge.
- **Time-respecting paths.** A login that happened before the compromise is
  not a path for the attacker; reachability that respects edge order is a
  different search, which spiderpandas does not do.
- **Typed edges** for logon types and privilege levels.

## How to demonstrate it

The Los Alamos "Comprehensive, Multi-Source Cyber-Security Events" data (Kent,
2015) has 58 days of authentication events with labeled red-team activity.
Replay it in time order, mark hosts compromised as red-team events appear, and
measure how early later compromised hosts were within $k$ hops, and the
per-event latency.

## Competitors and caveats

Security analytics platforms (SIEMs, graph-based detection products) keep
their own graphs. Without time-respecting paths, a reachability screen
overestimates exposure; it is a triage signal, not a finding.
