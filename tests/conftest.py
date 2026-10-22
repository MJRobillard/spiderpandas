import sys
from pathlib import Path

import numpy as np
from hypothesis import settings

# Let tests import the oracle and strategies helpers as top-level modules.
sys.path.insert(0, str(Path(__file__).parent))

# Per-example timing is not under test, and the first call of a compiled
# kernel includes its compilation.
settings.register_profile("spiderpandas", deadline=None)
settings.load_profile("spiderpandas")


def pytest_sessionstart(session):
    """Compile the numba kernels once, before any test is timed."""
    import spiderpandas as spd
    from spiderpandas._engines import get_engine

    if "numba" not in spd.available_engines():
        return
    g = spd.Graph.from_pandas(edges_frame([(0, 1)]), compute_stats=False)
    engine = get_engine("numba")
    for adjacency in (g.out_csr, g.in_csr, g._undirected_csr):
        mask = np.array([True, False])
        engine.multi_source_bfs(adjacency.indptr, adjacency.indices, mask, 1)
        labels = np.array([0, -1], dtype=np.int64)
        engine.per_candidate_bfs(
            adjacency.indptr, adjacency.indices, labels, np.array([1], dtype=np.int64), 1, 1, False
        )


def edges_frame(edges):
    import pandas as pd

    return pd.DataFrame(edges, columns=["src", "dst"])
