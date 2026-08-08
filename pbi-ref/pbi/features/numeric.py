"""Deterministic numeric primitives shared by every analytical stage.

Implemented directly on NumPy rather than pulled from SciPy/scikit-learn so
that the reference implementation has two runtime dependencies and so that
every statistic used in an assessment can be read in full here.  Each function
is pure and deterministic; randomised procedures take an explicit seed.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-12


def as_array(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def mean(values: list[float] | np.ndarray) -> float | None:
    arr = as_array(values)
    return float(arr.mean()) if arr.size else None


def std(values: list[float] | np.ndarray, ddof: int = 1) -> float | None:
    arr = as_array(values)
    if arr.size <= ddof:
        return None
    return float(arr.std(ddof=ddof))


def quantile(values: list[float] | np.ndarray, q: float) -> float | None:
    arr = as_array(values)
    if not arr.size:
        return None
    return float(np.quantile(arr, q))


def median(values: list[float] | np.ndarray) -> float | None:
    return quantile(values, 0.5)


def mad(values: list[float] | np.ndarray) -> float | None:
    """Median absolute deviation, scaled to be a consistent estimator of sigma."""
    arr = as_array(values)
    if not arr.size:
        return None
    med = float(np.median(arr))
    return float(1.4826 * np.median(np.abs(arr - med)))


def coefficient_of_variation(values: list[float] | np.ndarray) -> float | None:
    m = mean(values)
    s = std(values)
    if m is None or s is None or abs(m) < EPS:
        return None
    return float(s / abs(m))


def histogram(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    """Normalised histogram over a *fixed* range.

    The range is fixed by the caller rather than by the data so that two
    windows are binned identically; comparing histograms built on different
    supports is a common and silent source of spurious drift.
    """
    lo, hi = value_range
    if hi - lo < EPS:
        hi = lo + 1.0
    counts, _ = np.histogram(values, bins=bins, range=(lo, hi))
    total = counts.sum()
    if total == 0:
        return np.full(bins, 1.0 / bins)
    return counts.astype(float) / float(total)


def shannon_entropy_bits(probabilities: np.ndarray) -> float:
    p = probabilities[probabilities > 0]
    return float(-(p * np.log2(p)).sum())


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """JS divergence in bits; 0 = identical, 1 = maximally different."""
    m = 0.5 * (p + q)
    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / np.maximum(b[mask], EPS))).sum())
    return max(0.0, min(1.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    """Pearson correlation, or None when either series is constant."""
    if x.size != y.size or x.size < 3:
        return None
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float((xc**2).sum()) * float((yc**2).sum()))
    if denom < EPS:
        return None
    return float((xc * yc).sum() / denom)


def lagged_pearson(x: np.ndarray, y: np.ndarray, max_lag: int) -> tuple[int, float] | None:
    """Best (lag, r) over integer lags in ``[-max_lag, max_lag]``.

    Note the multiple-comparison hazard: scanning ``2*max_lag+1`` lags and
    keeping the maximum inflates |r| even for independent series.  Callers are
    expected to record ``max_lag`` and to treat the peak as optimistic; the
    coincidence adversarial test exists because of exactly this.
    """
    best: tuple[int, float] | None = None
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a, b = x[-lag:], y[: y.size + lag]
        elif lag > 0:
            a, b = x[: x.size - lag], y[lag:]
        else:
            a, b = x, y
        r = pearson(a, b)
        if r is None:
            continue
        if best is None or abs(r) > abs(best[1]):
            best = (lag, r)
    return best


def partial_correlation(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float | None:
    """Correlation of x and y after linearly removing z from both."""
    if not (x.size == y.size == z.size) or x.size < 4:
        return None
    def residual(a: np.ndarray) -> np.ndarray | None:
        zc = z - z.mean()
        denom = float((zc**2).sum())
        if denom < EPS:
            return None
        beta = float(((a - a.mean()) * zc).sum()) / denom
        return a - a.mean() - beta * zc
    rx, ry = residual(x), residual(y)
    if rx is None or ry is None:
        return None
    return pearson(rx, ry)


def spectral_peak(
    counts: np.ndarray, bin_width_s: float, min_period_s: float, max_period_s: float
) -> tuple[float | None, float]:
    """Dominant period of a binned count series and its share of total power.

    Returns ``(period_seconds, peak_power_ratio)``.  The ratio is the peak
    bin's share of non-DC power; it is a descriptive statistic, not a p-value,
    and the periodicity detector treats it as such.
    """
    n = counts.size
    if n < 8:
        return None, 0.0
    centred = counts - counts.mean()
    if float(np.abs(centred).sum()) < EPS:
        return None, 0.0
    power = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(n, d=bin_width_s)
    total = float(power[1:].sum())
    if total < EPS:
        return None, 0.0
    valid = np.zeros_like(power, dtype=bool)
    with np.errstate(divide="ignore"):
        periods = np.where(freqs > 0, 1.0 / np.maximum(freqs, EPS), np.inf)
    valid[1:] = (periods[1:] >= min_period_s) & (periods[1:] <= max_period_s)
    if not valid.any():
        return None, 0.0
    idx = int(np.argmax(np.where(valid, power, -np.inf)))
    ratio = float(power[idx] / total)
    return float(periods[idx]), max(0.0, min(1.0, ratio))


def symbolize(values: np.ndarray, breakpoints: list[float]) -> str:
    """Map values to symbols using fixed breakpoints (SAX-style, 3 letters)."""
    alphabet = "abcdefghij"
    out = []
    for v in values:
        idx = int(np.searchsorted(np.asarray(breakpoints), v, side="right"))
        out.append(alphabet[min(idx, len(alphabet) - 1)])
    return "".join(out)


def motif_statistics(symbols: str, motif_length: int = 3) -> tuple[int, float, list[str]]:
    """Count repeated n-grams in a symbol string.

    Returns ``(n_repeated_motifs, coverage, top_motifs)`` where coverage is the
    fraction of n-gram positions belonging to a motif that occurs more than
    once.
    """
    if len(symbols) < motif_length * 2:
        return 0, 0.0, []
    grams = [symbols[i : i + motif_length] for i in range(len(symbols) - motif_length + 1)]
    counts: dict[str, int] = {}
    for g in grams:
        counts[g] = counts.get(g, 0) + 1
    repeated = {g: c for g, c in counts.items() if c > 1}
    covered = sum(repeated.values())
    top = sorted(repeated, key=lambda g: (-repeated[g], g))[:5]
    return len(repeated), covered / len(grams), top


def robust_z(value: float, centre: float, scale: float) -> float:
    if scale is None or scale < EPS:
        return 0.0 if abs(value - centre) < EPS else math.inf
    return (value - centre) / scale


def permutation_pvalue(
    statistic: float,
    sample: np.ndarray,
    split_index: int,
    n_permutations: int,
    seed: int,
) -> float:
    """Two-sided permutation p-value for a difference-of-means split.

    Deterministic given ``seed``.  Used by the change-point detector so that
    its confidence is tied to a resampling distribution rather than to an
    arbitrary constant.
    """
    rng = np.random.default_rng(seed)
    n = sample.size
    if n < 4 or split_index < 2 or split_index > n - 2:
        return 1.0
    count = 0
    for _ in range(n_permutations):
        permuted = rng.permutation(sample)
        stat = abs(permuted[:split_index].mean() - permuted[split_index:].mean())
        if stat >= statistic:
            count += 1
    return (count + 1) / (n_permutations + 1)
