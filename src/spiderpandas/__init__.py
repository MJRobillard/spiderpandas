"""spiderpandas: selectivity-aware hop queries and graph features for data science."""

from spiderpandas._config import get_option, option_context, set_option
from spiderpandas._engines import available_engines
from spiderpandas._planner import QueryPlan
from spiderpandas._warmup import warmup
from spiderpandas.classes import ClassSpec, cls
from spiderpandas.graph import Graph
from spiderpandas.prepared import PreparedAnchors
from spiderpandas.stats import GraphStats

__version__ = "0.1.0"

__all__ = [
    "ClassSpec",
    "Graph",
    "GraphStats",
    "PreparedAnchors",
    "QueryPlan",
    "__version__",
    "available_engines",
    "cls",
    "get_option",
    "option_context",
    "set_option",
    "warmup",
]
