"""Root pytest configuration: skip optional-engine modules that cannot import."""

import importlib.util

# Doctest collection imports every module; each compiled engine needs its optional package.
collect_ignore_glob = [
    f"src/spiderpandas/_engines/{module}.py"
    for package, module in (("numba", "numba_engine"), ("spider_rust", "rust_engine"))
    if importlib.util.find_spec(package) is None
]
