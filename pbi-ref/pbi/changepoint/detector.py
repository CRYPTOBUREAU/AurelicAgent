"""Change-point detection by binary segmentation with a permutation null.

At each level the split maximising a standardised difference-of-means
statistic is found, and the *maximised* statistic is compared against its own
permutation distribution.  Testing the maximum rather than a pre-chosen split
is what keeps the p-value honest: scanning n-1 candidate splits and reporting
the best one without correction manufactures change points in white noise.

Temporal resolution is one feature window, and change points are reported with
that as their uncertainty.  A detector that reports a change "at t=7200.0" from
600-second windows is asserting precision it does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import (
    Assumption,
    ChangePoint,
    DetectionRecord,
    FeatureSeries,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore

METHOD = "changepoint.binary_segmentation.permutation"
METHOD_VERSION = "1.1.0"

LIMITATIONS = [
    "Detects changes in mean level only; a change in variance, in periodicity "
    "or in distribution shape at constant mean is invisible to this detector.",
    "Temporal resolution is one feature window; the reported time is the "
    "boundary of the first window after the change, not the change itself.",
    "Binary segmentation is greedy: two changes that partially cancel within a "
    "segment can hide each other.",
    "A symmetric excursion (A -> B -> A of comparable durations) is frequently "
    "missed entirely. No single split separates such a series, so the "
    "maximised split statistic is small while the permutation null — computed "
    "over the same bimodal values — is large. Both boundaries are then lost, "
    "not merely mislocated. This is demonstrated in the blind evaluation's "
    "regime_excursion scenario.",
    "The permutation null assumes exchangeable windows and therefore "
    "understates p when the feature series is autocorrelated.",
    "Changes within the first or last min_segment windows cannot be reported.",
]


@dataclass
class ChangePointConfig:
    min_segment: int = 3
    alpha: float = 0.05
    n_permutations: int = 499
    seed: int = 20240101
    max_changepoints: int = 6

    def as_dict(self) -> dict[str, float | int]:
        return {
            "min_segment": self.min_segment,
            "alpha": self.alpha,
            "n_permutations": self.n_permutations,
            "seed": self.seed,
            "max_changepoints": self.max_changepoints,
        }


def _best_split(values: np.ndarray, min_segment: int) -> tuple[int, float] | None:
    """Index and standardised statistic of the strongest mean shift."""
    n = values.size
    if n < 2 * min_segment:
        return None
    total_sd = float(values.std(ddof=1)) if n > 1 else 0.0
    if total_sd <= 1e-12:
        return None
    best: tuple[int, float] | None = None
    for k in range(min_segment, n - min_segment + 1):
        left, right = values[:k], values[k:]
        diff = abs(float(left.mean()) - float(right.mean()))
        stat = float(np.sqrt(k * (n - k) / n) * diff / total_sd)
        if best is None or stat > best[1]:
            best = (k, stat)
    return best


def _permutation_p(values: np.ndarray, statistic: float, config: ChangePointConfig, salt: int) -> float:
    rng = np.random.default_rng(config.seed + salt)
    count = 0
    for _ in range(config.n_permutations):
        best = _best_split(rng.permutation(values), config.min_segment)
        if best is not None and best[1] >= statistic:
            count += 1
    return (count + 1) / (config.n_permutations + 1)


def detect(
    store: ArtifactStore,
    series: FeatureSeries,
    config: ChangePointConfig | None = None,
) -> list[ChangePoint]:
    """Return change points found in ``series``, in time order."""
    config = config or ChangePointConfig()
    usable = [f for f in series.features if f.value is not None]
    if len(usable) < 2 * config.min_segment:
        return []

    values = np.asarray([f.value for f in usable], dtype=float)
    window_s = usable[0].window_end - usable[0].window_start

    found: list[tuple[int, float, float]] = []  # (index, statistic, p)
    segments: list[tuple[int, int]] = [(0, values.size)]
    salt = 0
    while segments and len(found) < config.max_changepoints:
        lo, hi = segments.pop(0)
        segment = values[lo:hi]
        best = _best_split(segment, config.min_segment)
        if best is None:
            continue
        k, statistic = best
        salt += 1
        p = _permutation_p(segment, statistic, config, salt)
        if p > config.alpha:
            continue
        index = lo + k
        found.append((index, statistic, p))
        segments.append((lo, index))
        segments.append((index, hi))

    changepoints: list[ChangePoint] = []
    for index, statistic, p in sorted(found):
        before = float(values[:index].mean()) if index else None
        after = float(values[index:].mean()) if index < values.size else None
        # local levels give a more faithful magnitude than global prefixes
        local_lo = max(0, index - config.min_segment * 2)
        local_hi = min(values.size, index + config.min_segment * 2)
        before_local = float(values[local_lo:index].mean()) if index > local_lo else before
        after_local = float(values[index:local_hi].mean()) if local_hi > index else after
        magnitude = abs((after_local or 0.0) - (before_local or 0.0))
        direction = (
            "INCREASE"
            if (after_local or 0.0) > (before_local or 0.0)
            else "DECREASE"
        )
        confidence = float(min(1.0 - p, 1.0 - 1.0 / (config.n_permutations + 1)))

        changepoint = ChangePoint(
            provenance=Provenance(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                inputs=[f.ref(role="feature_sample") for f in usable],
                assumptions=[
                    Assumption(
                        name="piecewise_constant_mean",
                        statement="Behavior is piecewise constant in the mean of this feature.",
                        violated_if="the process drifts continuously rather than stepping",
                    ),
                    Assumption(
                        name="window_exchangeability",
                        statement="Under the null the feature windows are exchangeable.",
                        violated_if="the feature series is autocorrelated",
                    ),
                ],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=confidence,
                basis=(
                    f"1 - permutation p of the maximised split statistic "
                    f"({config.n_permutations} permutations, seed {config.seed}); "
                    f"p={p:.4f}, ceiling {1 - 1 / (config.n_permutations + 1):.4f}"
                ),
                calibrated=False,
                caveats=["p is optimistic under autocorrelation"],
            ),
            target_id=series.target_id,
            channel=series.channel,
            feature_name=series.name,
            time=float(usable[index].window_start),
            time_uncertainty_s=float(window_s),
            before_level=before_local,
            after_level=after_local,
            magnitude=magnitude,
            direction=direction,  # type: ignore[arg-type]
            detection=DetectionRecord(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                statistic=statistic,
                statistic_name="max_standardized_mean_shift",
                threshold=config.alpha,
                limitations=LIMITATIONS,
            ),
        )
        store.put(changepoint)
        changepoints.append(changepoint)
    return changepoints
