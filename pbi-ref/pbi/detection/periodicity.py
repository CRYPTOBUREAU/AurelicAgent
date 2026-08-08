"""Periodicity and recurrence detection.

Periodicity is claimed from two independent measurements that must agree: the
spectral peak share of the binned event-count series, and the coefficient of
variation of inter-event intervals.  Requiring agreement costs sensitivity and
buys the thing that matters here — a bursty Poisson process produces spectral
peaks readily, and CV near 1.0 refuses them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import (
    Assumption,
    DetectionRecord,
    FeatureSeries,
    Pattern,
    PatternType,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore

PERIODICITY_METHOD = "detection.periodicity.spectral_cv_agreement"
PERIODICITY_VERSION = "1.1.0"

RECURRENCE_METHOD = "detection.recurrence.motif"
RECURRENCE_VERSION = "1.0.0"

BURST_METHOD = "detection.burst.interval_density"
BURST_VERSION = "1.0.0"

PERIODICITY_LIMITATIONS = [
    "A spectral peak at period P cannot be distinguished from one at P/2 or "
    "P/3 when harmonics carry comparable power.",
    "Windowing imposes a resolution floor: periods longer than half the window "
    "and shorter than twice the bin width are not observable at all.",
    "Irregular sampling aliases into apparent periodicity; sparse windows are "
    "the dominant false-positive source.",
    "Agreement between the spectral and interval statistics is required, so "
    "genuinely periodic behavior with high jitter is missed by design.",
]

RECURRENCE_LIMITATIONS = [
    "Motifs are computed over interval symbols quantised on globally fitted "
    "breakpoints; changing the analysed span changes the symbolisation.",
    "Short symbol strings make repeated n-grams likely by chance; coverage is "
    "not corrected for sequence length.",
    "A repeated motif is a repeated shape, not a repeated cause.",
]

BURST_LIMITATIONS = [
    "Burst density is relative to the window's own median interval, so a "
    "uniformly fast window looks no more bursty than a uniformly slow one.",
    "Bursts arising from observation batching are indistinguishable from "
    "bursts in the underlying process.",
]


@dataclass
class PeriodicityConfig:
    min_peak_ratio: float = 0.20
    max_iei_cv: float = 0.45
    min_period_consistency: float = 0.75

    def as_dict(self) -> dict[str, float]:
        return {
            "min_peak_ratio": self.min_peak_ratio,
            "max_iei_cv": self.max_iei_cv,
            "min_period_consistency": self.min_period_consistency,
        }


@dataclass
class RecurrenceConfig:
    min_motif_coverage: float = 0.5
    min_burst_density: float = 0.35

    def as_dict(self) -> dict[str, float]:
        return {
            "min_motif_coverage": self.min_motif_coverage,
            "min_burst_density": self.min_burst_density,
        }


def _at(series: FeatureSeries | None, window_start: float) -> float | None:
    if series is None:
        return None
    for feature in series.features:
        if feature.window_start == window_start:
            return feature.value
    return None


def _feature_at(series: FeatureSeries | None, window_start: float):
    if series is None:
        return None
    for feature in series.features:
        if feature.window_start == window_start:
            return feature
    return None


def detect_periodicity(
    store: ArtifactStore,
    peak_ratio_series: FeatureSeries,
    period_series: FeatureSeries,
    iei_cv_series: FeatureSeries,
    config: PeriodicityConfig | None = None,
) -> list[Pattern]:
    """Emit a PERIODICITY pattern where spectral and interval evidence agree."""
    config = config or PeriodicityConfig()
    patterns: list[Pattern] = []

    periods = [f.value for f in period_series.features if f.value is not None]
    period_median = float(np.median(periods)) if periods else None

    for ratio_feature in peak_ratio_series.features:
        ratio = ratio_feature.value
        if ratio is None or ratio < config.min_peak_ratio:
            continue
        window_start = ratio_feature.window_start
        cv = _at(iei_cv_series, window_start)
        period = _at(period_series, window_start)
        if cv is None or period is None or cv > config.max_iei_cv:
            continue

        # how close this window's period is to the record-wide median period
        consistency = 1.0
        if period_median and period_median > 0:
            consistency = float(
                max(0.0, 1.0 - abs(period - period_median) / max(period_median, 1e-9))
            )

        confidence = float(
            min(
                0.9,
                (min(ratio / max(config.min_peak_ratio, 1e-9), 3.0) / 3.0) * 0.4
                + (1.0 - min(cv / max(config.max_iei_cv, 1e-9), 1.0)) * 0.3
                + consistency * 0.3,
            )
        )
        basis = (
            f"weighted agreement of three statistics: spectral peak share "
            f"{ratio:.3f} (threshold {config.min_peak_ratio}), interval CV {cv:.3f} "
            f"(threshold {config.max_iei_cv}), period consistency {consistency:.3f} "
            f"against a record-wide median period of "
            f"{period_median:.1f}s; ceiling 0.90 because no null distribution was simulated"
        )

        inputs = [
            f.ref(role=role)
            for f, role in (
                (ratio_feature, "spectral_peak_ratio"),
                (_feature_at(period_series, window_start), "spectral_period"),
                (_feature_at(iei_cv_series, window_start), "interval_cv"),
            )
            if f is not None
        ]

        pattern = Pattern(
            provenance=Provenance(
                method=PERIODICITY_METHOD,
                method_version=PERIODICITY_VERSION,
                parameters=config.as_dict(),
                inputs=inputs,
                assumptions=[
                    Assumption(
                        name="stationary_within_window",
                        statement="The generating process does not change within a window.",
                        violated_if="a change point falls inside the window",
                    )
                ],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(confidence=confidence, basis=basis, calibrated=False),
            target_id=peak_ratio_series.target_id,
            pattern_type=PatternType.PERIODICITY,
            channel=peak_ratio_series.channel,
            feature_name="spectral_peak_ratio",
            window_start=ratio_feature.window_start,
            window_end=ratio_feature.window_end,
            description=(
                f"events recur with period ~{period:.1f}s "
                f"(peak share {ratio:.2f}, interval CV {cv:.2f})"
            ),
            detection=DetectionRecord(
                method=PERIODICITY_METHOD,
                method_version=PERIODICITY_VERSION,
                parameters=config.as_dict(),
                statistic=float(ratio),
                statistic_name="spectral_peak_ratio",
                threshold=config.min_peak_ratio,
                limitations=PERIODICITY_LIMITATIONS,
            ),
            measurements={
                "period_s": float(period),
                "peak_ratio": float(ratio),
                "iei_cv": float(cv),
                "period_consistency": consistency,
            },
        )
        store.put(pattern)
        patterns.append(pattern)
    return patterns


def detect_recurrence(
    store: ArtifactStore,
    motif_coverage_series: FeatureSeries,
    recurrence_interval_series: FeatureSeries,
    config: RecurrenceConfig | None = None,
) -> list[Pattern]:
    """Emit RECURRENCE_MOTIF patterns for windows dominated by repeated motifs."""
    config = config or RecurrenceConfig()
    patterns: list[Pattern] = []
    for feature in motif_coverage_series.features:
        coverage = feature.value
        if coverage is None or coverage < config.min_motif_coverage:
            continue
        interval = _at(recurrence_interval_series, feature.window_start)
        inputs = [feature.ref(role="motif_coverage")]
        interval_feature = _feature_at(recurrence_interval_series, feature.window_start)
        if interval_feature is not None:
            inputs.append(interval_feature.ref(role="recurrence_interval"))

        confidence = float(min(0.85, coverage))
        pattern = Pattern(
            provenance=Provenance(
                method=RECURRENCE_METHOD,
                method_version=RECURRENCE_VERSION,
                parameters=config.as_dict(),
                inputs=inputs,
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=confidence,
                basis=(
                    f"motif coverage {coverage:.2f} taken directly as confidence, "
                    "capped at 0.85; no chance-level correction for sequence length "
                    "is applied, so short windows are over-credited"
                ),
                calibrated=False,
                caveats=["no null model for motif recurrence in short sequences"],
            ),
            target_id=motif_coverage_series.target_id,
            pattern_type=PatternType.RECURRENCE_MOTIF,
            channel=motif_coverage_series.channel,
            feature_name="motif_coverage",
            window_start=feature.window_start,
            window_end=feature.window_end,
            description=(
                f"{coverage:.0%} of interval n-grams belong to a repeated motif"
                + (f"; median recurrence interval {interval:.1f}s" if interval else "")
            ),
            detection=DetectionRecord(
                method=RECURRENCE_METHOD,
                method_version=RECURRENCE_VERSION,
                parameters=config.as_dict(),
                statistic=float(coverage),
                statistic_name="motif_coverage",
                threshold=config.min_motif_coverage,
                limitations=RECURRENCE_LIMITATIONS,
            ),
            measurements={
                "motif_coverage": float(coverage),
                "recurrence_interval_s": float(interval) if interval is not None else None,
            },
        )
        store.put(pattern)
        patterns.append(pattern)
    return patterns


def detect_bursts(
    store: ArtifactStore,
    burst_density_series: FeatureSeries,
    config: RecurrenceConfig | None = None,
) -> list[Pattern]:
    """Emit BURST patterns for windows with clustered inter-event intervals."""
    config = config or RecurrenceConfig()
    patterns: list[Pattern] = []
    for feature in burst_density_series.features:
        density = feature.value
        if density is None or density < config.min_burst_density:
            continue
        pattern = Pattern(
            provenance=Provenance(
                method=BURST_METHOD,
                method_version=BURST_VERSION,
                parameters=config.as_dict(),
                inputs=[feature.ref(role="burst_density")],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=float(min(0.8, density)),
                basis=(
                    f"burst density {density:.2f} taken as confidence, capped at 0.80; "
                    "the statistic is relative to the window's own median interval and "
                    "carries no absolute meaning"
                ),
                calibrated=False,
            ),
            target_id=burst_density_series.target_id,
            pattern_type=PatternType.BURST,
            channel=burst_density_series.channel,
            feature_name="burst_density",
            window_start=feature.window_start,
            window_end=feature.window_end,
            description=f"{density:.0%} of intervals are short relative to the window median",
            detection=DetectionRecord(
                method=BURST_METHOD,
                method_version=BURST_VERSION,
                parameters=config.as_dict(),
                statistic=float(density),
                statistic_name="burst_density",
                threshold=config.min_burst_density,
                limitations=BURST_LIMITATIONS,
            ),
            measurements={"burst_density": float(density)},
        )
        store.put(pattern)
        patterns.append(pattern)
    return patterns
