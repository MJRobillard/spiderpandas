"""Wald's sequential probability ratio test, used to decide when to replan.

A forward search from a candidate reads adjacency entries until one points at
a labeled node. The planner's cost model treats each entry as a Bernoulli
trial with a hit rate it estimates from the global edge share. When the
anchors cluster, candidates far from them hit far less often than that, and
their searches cost far more than planned.

While the candidates are searched in batches, a test weighs what the
searches observed between two hit rates: the planner's estimate, and the
rate at which a deeper split would become cheaper. Crossing Wald's upper
threshold triggers a replan; crossing the lower one ends the test.
``docs/theory.md`` section 6 describes the procedure.

Two tests are available, differing in how they treat the nuisance in the
data. :class:`PooledTest` counts every entry read as one Bernoulli trial
with a single hit rate. Entries inside one search are correlated, and each
search is cut off by its own neighborhood, so its error rates are only
nominal. :class:`ConditionalTest` takes each candidate as one trial and
conditions on how far its search can reach, which removes the candidate's
degree and its reach cap from the comparison. With an estimated reach of
``r_i`` entries, candidate ``i`` misses with probability ``(1 - p) ** r_i``
if its entries were independent trials. They are not, so each candidate
draws its own hit rate from a beta distribution with mean ``p`` and
concentration ``DISPERSION`` (beta-binomial), and misses with probability
``B(a, b + r_i) / B(a, b)``, ``a = DISPERSION * p``, ``b = DISPERSION * (1 -
p)``. A long fruitless search is then strong but not overwhelming evidence.
The concentration is a nuisance parameter, fixed here; ``math.inf`` recovers
independent entries.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

__all__ = ["ConditionalTest", "PooledTest", "batches"]

# Error rates of the test: alpha is the chance of replanning when the
# planner's estimate is right, beta of not replanning when hits come at the
# switch rate. A wrong decision costs time, never correctness.
ALPHA = 0.01
BETA = 0.01
# Fewer candidates than this are searched in one call, without a test.
MIN_CANDIDATES = 256
# The first batch is this large; batches double while sampling.
FIRST_BATCH = 32
# Candidates drawn at random, in doubling batches, before the rest are
# searched in their own order.
SAMPLE_SIZE = 4_096
# After the sample, the rest is split into about this many batches.
REST_BATCHES = 16
# Which test triggers replans: "conditional", "pooled", or None for the
# budget trigger alone. Benchmarks change it to compare them.
TEST: str | None = "conditional"
# Concentration of the per-candidate hit rate in ConditionalTest: smaller is
# more spread between candidates; math.inf treats every entry as independent.
DISPERSION = 10.0


class _WaldTest:
    """Wald's thresholds on a log-likelihood ratio of the switch rate to the expected one.

    Parameters
    ----------
    expected : float
        Hit rate per entry read that the plan assumes (H0).
    switch : float
        Hit rate below which a deeper split is cheaper (H1); smaller than
        `expected`.
    alpha, beta : float, optional
        Error rates; default to the module's ``ALPHA`` and ``BETA``.
    """

    def __init__(
        self, expected: float, switch: float, alpha: float | None = None, beta: float | None = None
    ) -> None:
        if not 0 < switch < expected < 1:
            raise ValueError(
                f"rates must satisfy 0 < switch < expected < 1, got {switch} and {expected}"
            )
        alpha = ALPHA if alpha is None else alpha
        beta = BETA if beta is None else beta
        self.expected = expected
        self.switch = switch
        self.upper = math.log((1 - beta) / alpha)
        self.lower = math.log(beta / (1 - alpha))
        self.log_likelihood_ratio = 0.0

    def observe(
        self, hit: npt.NDArray[np.bool_], reach: npt.NDArray[np.float64], entries: int
    ) -> str | None:
        """Add one batch: which candidates hit, their estimated reach, and the entries read."""
        raise NotImplementedError

    def _decide(self) -> str | None:
        """``"switch"`` or ``"stay"`` once a threshold is crossed, else ``None``."""
        if self.log_likelihood_ratio >= self.upper:
            return "switch"
        if self.log_likelihood_ratio <= self.lower:
            return "stay"
        return None


class PooledTest(_WaldTest):
    """Every entry read is one Bernoulli trial with the same hit rate."""

    def update(self, hits: int, entries: int) -> str | None:
        """Add a batch's hits and entries read, and return the decision, if any.

        Returns
        -------
        {"switch", "stay"} or None
            ``"switch"`` when the evidence favors the switch rate, ``"stay"``
            when it favors the expected rate, ``None`` while undecided.
        """
        hit = math.log(self.switch / self.expected)
        miss = math.log((1 - self.switch) / (1 - self.expected))
        self.log_likelihood_ratio += hits * hit + max(entries - hits, 0) * miss
        return self._decide()

    def observe(
        self, hit: npt.NDArray[np.bool_], reach: npt.NDArray[np.float64], entries: int
    ) -> str | None:
        return self.update(int(np.count_nonzero(hit)), entries)


class ConditionalTest(_WaldTest):
    """Every candidate is one trial, conditioned on how many entries its search can reach.

    Parameters
    ----------
    expected, switch, alpha, beta
        As for :class:`PooledTest`.
    dispersion : float, optional
        Concentration of the candidates' hit rates around the tested rate;
        defaults to the module's ``DISPERSION``. ``math.inf`` treats every
        entry as an independent trial.
    """

    def __init__(
        self,
        expected: float,
        switch: float,
        alpha: float | None = None,
        beta: float | None = None,
        dispersion: float | None = None,
    ) -> None:
        super().__init__(expected, switch, alpha, beta)
        self.dispersion = DISPERSION if dispersion is None else dispersion
        if not self.dispersion > 0:
            raise ValueError(f"dispersion must be positive, got {self.dispersion}")

    def _log_miss(self, rate: float, reach: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Log-probability that a search reading `reach` entries finds nothing."""
        if math.isinf(self.dispersion):
            return reach * math.log1p(-rate)
        a = self.dispersion * rate
        b = self.dispersion - a
        return gammaln(b + reach) + gammaln(a + b) - gammaln(b) - gammaln(a + b + reach)

    def update(self, hit: npt.NDArray[np.bool_], reach: npt.NDArray[np.float64]) -> str | None:
        """Add a batch of candidates, and return the decision, if any.

        Parameters
        ----------
        hit : numpy.ndarray of bool
            Whether each candidate's search found a labeled node.
        reach : numpy.ndarray of float
            Entries each search could read before exhausting its
            neighborhood; values below 1 count as 1.

        Returns
        -------
        {"switch", "stay"} or None
            As for :meth:`PooledTest.update`.
        """
        r = np.maximum(np.asarray(reach, dtype=np.float64), 1.0)
        miss_expected = self._log_miss(self.expected, r)
        miss_switch = self._log_miss(self.switch, r)
        # log(1 - P(miss)), computed without cancellation.
        hit_ratio = np.log(-np.expm1(miss_switch)) - np.log(-np.expm1(miss_expected))
        self.log_likelihood_ratio += float(
            np.where(hit, hit_ratio, miss_switch - miss_expected).sum()
        )
        return self._decide()

    def observe(
        self, hit: npt.NDArray[np.bool_], reach: npt.NDArray[np.float64], entries: int
    ) -> str | None:
        return self.update(hit, reach)


TESTS: dict[str, type[_WaldTest]] = {"pooled": PooledTest, "conditional": ConditionalTest}


def batches(
    pending: npt.NDArray[np.int64], rng: np.random.Generator
) -> Iterator[npt.NDArray[np.int64]]:
    """Split `pending` into batches whose first ones are a random sample.

    Early decisions rest on the first batches, which are drawn at random so
    that candidates ordered by region do not bias the test. Each batch is
    sorted, which keeps the searches' memory access in node order.
    """
    n = len(pending)
    order = rng.permutation(n) if n <= SAMPLE_SIZE else rng.choice(n, SAMPLE_SIZE, replace=False)
    size = FIRST_BATCH
    start = 0
    while start < len(order):
        yield pending[np.sort(order[start : start + size])]
        start += size
        size *= 2
    if len(order) == n:
        return
    rest = np.ones(n, dtype=bool)
    rest[order] = False
    remaining = pending[rest]
    chunk = max(size, -(-len(remaining) // REST_BATCHES))
    for start in range(0, len(remaining), chunk):
        yield remaining[start : start + chunk]
