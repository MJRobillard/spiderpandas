"""Library-wide options, with the same interface as pandas' option system."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from spiderpandas._engines import ENGINE_NAMES

__all__ = ["get_option", "option_context", "set_option"]


def _validate_engine(value: Any) -> None:
    if value not in ENGINE_NAMES:
        raise ValueError(f"compute.engine must be one of {list(ENGINE_NAMES)}, got {value!r}")


def _validate_threads(value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"compute.threads must be a positive integer, got {value!r}")


def _validate_adaptive(value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"planner.adaptive must be True or False, got {value!r}")


_DEFAULTS: dict[str, Any] = {
    "compute.engine": os.environ.get("SPIDERPANDAS_ENGINE", "auto"),
    "compute.threads": 1,
    "planner.adaptive": False,
}
_VALIDATORS: dict[str, Callable[[Any], None]] = {
    "compute.engine": _validate_engine,
    "compute.threads": _validate_threads,
    "planner.adaptive": _validate_adaptive,
}
for _key, _value in _DEFAULTS.items():
    _VALIDATORS[_key](_value)
_options: dict[str, Any] = dict(_DEFAULTS)


def _check_key(key: str) -> None:
    if key not in _options:
        raise KeyError(f"no option {key!r}; available options: {sorted(_options)}")


def get_option(key: str) -> Any:
    """Return the current value of an option.

    Parameters
    ----------
    key : str
        Option name. Available options:

        ``compute.engine`` : {"auto", "numpy", "numba", "rust"}, default "auto"
            Engine that runs graph searches. ``"auto"`` uses ``"numba"`` when
            it is installed (``pip install "spiderpandas[fast]"``) and
            ``"numpy"`` otherwise; ``"rust"``, single-threaded, is opt-in
            where its extension is built. The environment variable
            ``SPIDERPANDAS_ENGINE`` sets the default.

        ``compute.threads`` : int, default 1
            Threads the numba engine may use for the large layers of a
            search from the anchors. The default keeps every search
            single-threaded. Values above Numba's thread count
            (``NUMBA_NUM_THREADS``) use that many.

        ``planner.adaptive`` : bool, default False
            Experimental. Let a query planned with ``strategy="auto"``
            switch to a deeper split while it runs, when searches from the
            candidates find anchors much less often than planned. Answers
            are the same either way; the batching it needs costs about 20%
            on queries that never switch (``docs/theory.md`` section 6).

    Returns
    -------
    object

    Raises
    ------
    KeyError
        If no option is called `key`.

    Examples
    --------
    >>> import spiderpandas as spd
    >>> spd.get_option("compute.engine") in {"auto", "numpy", "numba"}
    True
    """
    _check_key(key)
    return _options[key]


def set_option(key: str, value: Any) -> None:
    """Set the value of an option.

    Parameters
    ----------
    key : str
        Option name; see :func:`get_option`.
    value : object
        New value.

    Raises
    ------
    KeyError
        If no option is called `key`.
    ValueError
        If `value` is not valid for the option.
    """
    _check_key(key)
    _VALIDATORS[key](value)
    _options[key] = value


@contextmanager
def option_context(*args: Any) -> Iterator[None]:
    """Set options temporarily, restoring their previous values on exit.

    Parameters
    ----------
    *args : str, object
        Alternating option names and values, as in
        :func:`pandas.option_context`.

    Examples
    --------
    >>> import spiderpandas as spd
    >>> with spd.option_context("compute.engine", "numpy"):
    ...     spd.get_option("compute.engine")
    'numpy'
    """
    if len(args) % 2:
        raise ValueError("option_context needs alternating option names and values")
    pairs = list(zip(args[::2], args[1::2], strict=True))
    previous = [(key, get_option(key)) for key, _ in pairs]
    try:
        for key, value in pairs:
            set_option(key, value)
        yield
    finally:
        for key, value in previous:
            _options[key] = value
