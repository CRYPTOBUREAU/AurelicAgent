"""Anomaly detection against a fitted baseline.

Confidence is an **empirical exceedance rate**, not a transformed z-score:

    p = (#baseline samples at least as extreme + 1) / (n_baseline + 1)
    confidence = 1 - p

This has two properties worth the extra bookkeeping.  It makes no normality
assumption, and it is *bounded by the baseline sample size* — a baseline fitted
on 8 windows cannot express more than 0.89 confidence, which is exactly right,
because 8 windows cannot tell you that something happens less than once in
fifty.  Detectors that map z to a Gaussian tail probability will happily report
0.9999 from those same 8 points.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import (
    Assumption,
    Baseline,
    DetectionRecord,
    FeatureSeries,
    Pattern,
    PatternType,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore
from ..features import numeric as num

METHOD = "detection.anomaly.robust_z"
METHOD_VERSION = "1.1.0"

LIMITATIONS = [
    "Assumes the baseline's fitting window contained ordinary behavior; a "
    "contaminated baseline suppresses exactly the anomalies it was fitted on.",
    "Judges each window independently; a sustained shift produces a run of "
    "anomalies rather than one finding, and a slow drift may produce none.",
    "Confidence is bounded above by the baseline sample size and is not "
    "calibrated against any external frequency.",
    "MAD is zero for constant baselines; those windows are reported as "
    "non-evaluable rather than as infinitely anomalous.",
]


@dataclass
class AnomalyConfig:
    z_threshold: float = 3.5
    min_baseline_n: int = 5

    def as_dict(self) -> dict[str, float | int]:
        return {"z_threshold": self.z_threshold, "min_baseline_n": self.min_baseline_n}


def _empirical_confidence(z: float, baseline: Baseline, sample: np.ndarray) -> tuple[float, str]:
    centre = baseline.expected or 0.0
    scale = baseline.distribution.mad or 0.0
    n = sample.size
    if scale <= 0 or n == 0:
        return 0.0, "baseline scale is zero; exceedance rate undefined"
    baseline_z = np.abs((sample - centre) / scale)
    exceed = int((baseline_z >= abs(z)).sum())
    p = (exceed + 1) / (n + 1)
    return float(min(1.0 - p, 1.0 - 1.0 / (n + 1))), (
        f"empirical exceedance: {exceed}/{n} baseline windows were at least as "
        f"extreme (p={p:.3f}); ceiling {1 - 1 / (n + 1):.3f} set by baseline size"
    )


def detect(
    store: ArtifactStore,
    series: FeatureSeries,
    baseline: Baseline,
    config: AnomalyConfig | None = None,
) -> list[Pattern]:
    """Emit an ANOMALY pattern for each window outside baseline tolerance."""
    config = config or AnomalyConfig()
    if baseline.n_features_used < config.min_baseline_n:
        return []

    centre = baseline.expected
    scale = baseline.distribution.mad or 0.0
    if centre is None or scale <= 0:
        return []

    sample = np.asarray(
        [
            f.value
            for f in series.features
            if f.value is not None
            and baseline.fit_window_start <= f.window_start < baseline.fit_window_end
        ],
        dtype=float,
    )

    patterns: list[Pattern] = []
    for feature in series.features:
        if feature.value is None:
            continue
        z = num.robust_z(feature.value, centre, scale)
        if not np.isfinite(z) or abs(z) < config.z_threshold:
            continue

        confidence, basis = _empirical_confidence(z, baseline, sample)
        caveats = []
        if baseline.contamination.suspected_contaminated:
            caveats.append(
                "baseline reported possible contamination; this anomaly's "
                "significance is conditional on a baseline that may already "
                "encode abnormal behavior"
            )
        pattern = Pattern(
            provenance=Provenance(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                inputs=[
                    feature.ref(role="observed_feature"),
                    baseline.ref(role="baseline"),
                ],
                assumptions=[
                    Assumption(
                        name="baseline_validity",
                        statement="The baseline describes ordinary behavior for this feature.",
                        violated_if="the fitting window overlapped the behavior under test",
                    )
                ],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=confidence,
                basis=basis,
                calibrated=False,
                caveats=caveats,
            ),
            target_id=series.target_id,
            pattern_type=PatternType.ANOMALY,
            channel=series.channel,
            feature_name=series.name,
            window_start=feature.window_start,
            window_end=feature.window_end,
            description=(
                f"{series.name} = {feature.value:.4g} is {abs(z):.2f} robust SD "
                f"{'above' if z > 0 else 'below'} the {baseline.baseline_kind.value.lower()} "
                f"baseline ({centre:.4g})"
            ),
            detection=DetectionRecord(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                statistic=float(z),
                statistic_name="robust_z",
                threshold=config.z_threshold,
                limitations=LIMITATIONS,
            ),
            measurements={
                "robust_z": float(z),
                "observed": float(feature.value),
                "expected": float(centre),
                "scale_mad": float(scale),
            },
        )
        store.put(pattern)
        patterns.append(pattern)
    return patterns
