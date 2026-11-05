"""Search engines: interchangeable implementations of the same kernels.

``numpy`` is the always-available reference. ``numba`` compiles the kernels to
native code and is installed with ``pip install "spiderpandas[fast]"``. ``rust``
is the same kernels compiled ahead of time, available where the extension
package ``spider_rust`` is installed; ``"auto"`` does not choose it yet.
"""

from __future__ import annotations

import functools
import importlib.util

from spiderpandas._engines.base import (
    UNREACHED,
    CandidateResult,
    CountResult,
    Engine,
    SearchResult,
    Workspace,
)

__all__ = [
    "ENGINE_NAMES",
    "UNREACHED",
    "CandidateResult",
    "CountResult",
    "Engine",
    "SearchResult",
    "Workspace",
    "available_engines",
    "get_engine",
]

ENGINE_NAMES = ("auto", "numpy", "numba", "rust")


@functools.cache
def _numba_installed() -> bool:
    return importlib.util.find_spec("numba") is not None


@functools.cache
def _rust_installed() -> bool:
    return importlib.util.find_spec("spider_rust") is not None


def available_engines() -> list[str]:
    """Return the names of the engines usable in this environment."""
    names = ["numpy"]
    if _numba_installed():
        names.append("numba")
    if _rust_installed():
        names.append("rust")
    return names


def get_engine(name: str) -> Engine:
    """Return the engine called `name`.

    ``"auto"`` selects ``"numba"`` when it is installed and ``"numpy"``
    otherwise.

    Raises
    ------
    ValueError
        If `name` is not an engine.
    ImportError
        If ``"numba"`` or ``"rust"`` is requested but not installed.
    """
    if name not in ENGINE_NAMES:
        raise ValueError(f"unknown engine {name!r}; choose from {list(ENGINE_NAMES)}")
    if name == "auto":
        name = "numba" if _numba_installed() else "numpy"
    if name == "numba":
        if not _numba_installed():
            raise ImportError(
                'the numba engine requires numba; install it with pip install "spiderpandas[fast]"'
            )
        from spiderpandas._engines import numba_engine

        return numba_engine.ENGINE
    if name == "rust":
        if not _rust_installed():
            raise ImportError("the rust engine requires the spider_rust package")
        from spiderpandas._engines import rust_engine

        return rust_engine.ENGINE
    from spiderpandas._engines import numpy_engine

    return numpy_engine.ENGINE
