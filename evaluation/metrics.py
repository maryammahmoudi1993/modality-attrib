"""Rates with confidence intervals and null-calibrated thresholds."""

import math

import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must lie in [0, n]")
    p = k / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(flags: list[bool]) -> dict[str, float]:
    """Proportion of True with its Wilson interval and the counts behind it."""
    n = len(flags)
    k = int(sum(bool(f) for f in flags))
    lo, hi = wilson_interval(k, n)
    return {"rate": k / n, "lo": lo, "hi": hi, "k": k, "n": n}


def null_threshold(null_stats: list[float], level: float = 0.95) -> float:
    """Threshold exceeded by about (1 - level) of statistics from the null runs."""
    if len(null_stats) < 2:
        raise ValueError("need at least 2 null statistics")
    return float(np.quantile(np.asarray(null_stats, dtype=float), level))
