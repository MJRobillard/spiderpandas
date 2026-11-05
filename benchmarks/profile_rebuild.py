"""Where does a spiderpandas rebuild spend its time? (ConceptNet, string ids, 5.7M edges)."""

from __future__ import annotations

import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from bench_memory_graph import build_graph, load_conceptnet

import spiderpandas as spd

raw = load_conceptnet(Path(sys.argv[1]))
g, src, dst, pairs = build_graph(raw, "both")
nodes = pd.DataFrame({"id": g.ids})
print(f"{g.n_nodes:,} nodes, {len(pairs):,} edges")

for label, kwargs in (("default", {}), ("compute_stats=False", {"compute_stats": False})):
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        spd.Graph.from_pandas(pairs, nodes, **kwargs)
        best = min(best, time.perf_counter() - start)
    print(f"from_pandas {label}: {best:.2f} s")

# Integer ids, no node table: the cheapest input.
int_edges = pd.DataFrame({"src": src, "dst": dst})
best = float("inf")
for _ in range(3):
    start = time.perf_counter()
    spd.Graph.from_pandas(int_edges, pd.DataFrame({"id": np.arange(g.n_nodes)}))
    best = min(best, time.perf_counter() - start)
print(f"from_pandas, integer ids: {best:.2f} s")

prof = cProfile.Profile()
prof.enable()
spd.Graph.from_pandas(pairs, nodes)
prof.disable()
pstats.Stats(prof).sort_stats("cumulative").print_stats(14)
