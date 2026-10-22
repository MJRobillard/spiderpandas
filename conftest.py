"""Root pytest configuration: skip optional-engine modules that cannot import."""

import importlib.util

# Doctest collection imports every module; the numba engine needs the optional extra.
collect_ignore_glob = (
    [] if importlib.util.find_spec("numba") else ["src/spiderpandas/_engines/numba_engine.py"]
)
