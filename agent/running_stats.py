"""
Running statistics — Welford's online mean/variance.

A tiny, dependency-free primitive for accumulating the mean and variance of a
stream of scalars in O(1) per sample, without retaining the samples.  It's the
shared substrate for the unbiased per-process "gist" (ParametricModel) and is
meant to be reused by any downstream learner that needs streaming moments —
per-dimension outcome stats, exemplar feature normalisation, reward baselines,
etc.

Welford's algorithm is numerically stable (no catastrophic cancellation from
the naive "sum of squares minus square of sum"), and `merge` lets independently
accumulated stats be combined (parallel/batch aggregation) via Chan et al.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RunningStats:
    """Online mean and variance of a scalar stream (Welford).

    Usage::

        s = RunningStats()
        for x in stream:
            s.update(x)
        s.mean, s.variance, s.std, s.n

    Variance is the *sample* variance (Bessel's n−1 correction); it is 0 until
    at least two samples have been seen.  Use `population_variance` for the n
    denominator when that's wanted (e.g. a known-complete population).
    """

    n:    int   = 0
    mean: float = 0.0
    _m2:  float = 0.0   # running sum of squared deviations from the current mean

    def update(self, x: float) -> None:
        """Fold one sample into the running mean and variance."""
        x = float(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (x - self.mean)

    @property
    def population_variance(self) -> float:
        """Variance with the n denominator (0 when no samples)."""
        return self._m2 / self.n if self.n > 0 else 0.0

    @property
    def variance(self) -> float:
        """Sample variance (n−1 denominator); 0 until two samples are seen."""
        return self._m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        """Sample standard deviation."""
        return self.variance ** 0.5

    @property
    def std_error(self) -> float:
        """Standard error of the mean (σ/√n); 0 until two samples are seen."""
        return (self.variance / self.n) ** 0.5 if self.n > 1 else 0.0

    def merge(self, other: "RunningStats") -> None:
        """Combine *other*'s accumulated stats into this one (Chan et al.).

        Lets stats gathered independently (e.g. per shard, or a batch) be
        aggregated without the underlying samples.
        """
        if other.n == 0:
            return
        if self.n == 0:
            self.n, self.mean, self._m2 = other.n, other.mean, other._m2
            return
        total = self.n + other.n
        delta = other.mean - self.mean
        self.mean = (self.n * self.mean + other.n * other.mean) / total
        self._m2 = self._m2 + other._m2 + delta * delta * self.n * other.n / total
        self.n = total

    def to_dict(self) -> dict[str, Any]:
        return {
            "n":        self.n,
            "mean":     self.mean,
            "variance": self.variance,
            "std":      self.std,
        }

    def __repr__(self) -> str:
        return f"RunningStats(n={self.n}, mean={self.mean:.4g}, std={self.std:.4g})"
