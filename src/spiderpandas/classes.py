"""Node-class predicates.

A *class* is the set of nodes whose attributes equal given values, such as all
nodes with ``is_dead == True``. Classes are the most common way to declare the
anchors of a hop query, and the statistics spiderpandas keeps about them drive
its query planner.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = ["ClassSpec", "cls"]


@dataclass(frozen=True)
class ClassSpec:
    """An immutable conjunction of ``column == value`` conditions.

    Prefer constructing instances with :func:`cls`.

    Parameters
    ----------
    conditions : tuple of (str, hashable) pairs
        Column/value pairs; a node belongs to the class when every pair matches.

    See Also
    --------
    cls : Convenience constructor.
    Graph.members : Ids of the nodes in a class.
    Graph.class_stats : Size and edge volume of a class.
    """

    conditions: tuple[tuple[str, Hashable], ...]

    def __post_init__(self) -> None:
        if not self.conditions:
            raise ValueError("a class needs at least one condition")

    def mask(self, nodes: pd.DataFrame) -> npt.NDArray[np.bool_]:
        """Return a positional boolean mask of the rows of `nodes` in this class.

        Missing values never match.

        Parameters
        ----------
        nodes : DataFrame
            Node attribute table.

        Returns
        -------
        numpy.ndarray of bool
            ``True`` where every condition holds.

        Raises
        ------
        KeyError
            If a condition names a column absent from `nodes`.

        Examples
        --------
        >>> import pandas as pd
        >>> import spiderpandas as spd
        >>> nodes = pd.DataFrame({"in_trouble": [False, True, None]})
        >>> spd.cls(in_trouble=True).mask(nodes)
        array([False,  True, False])
        """
        missing = [col for col, _ in self.conditions if col not in nodes.columns]
        if missing:
            raise KeyError(f"class refers to unknown node columns: {missing}")
        result = np.ones(len(nodes), dtype=bool)
        for col, value in self.conditions:
            result &= nodes[col].eq(cast(Any, value)).fillna(False).to_numpy(dtype=bool)
        return result

    def __repr__(self) -> str:
        args = ", ".join(f"{col}={value!r}" for col, value in self.conditions)
        return f"cls({args})"


def cls(conditions: Mapping[str, Hashable] | None = None, /, **equals: Hashable) -> ClassSpec:
    """Declare a node class by attribute equality.

    Parameters
    ----------
    conditions : mapping, optional
        Column/value pairs, for column names that are not valid Python
        identifiers.
    **equals
        Column/value pairs given as keyword arguments.

    Returns
    -------
    ClassSpec

    Examples
    --------
    >>> import spiderpandas as spd
    >>> spd.cls(is_dead=True)
    cls(is_dead=True)
    >>> spd.cls({"risk tier": "high"}, region="EU")
    cls(risk tier='high', region='EU')
    """
    merged = {**(conditions or {}), **equals}
    return ClassSpec(tuple(merged.items()))
