"""Distribution-drift detection over the ``drift_js`` feature series."""

from __future__ import annotations

from dataclasses import dataclass

from ..models import (
    Baseline,
    DetectionRecord,
    FeatureSeries,
    Pattern,
    PatternType,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore

METHOD = "detection.drift.js_threshold"
METHOD_VERSION = "1.0.0"

LIMITATIONS = [
    "Compares each window only with its immediate predecessor, so a slow "
    "monotone drift produces small per-step divergences and may be missed "
    "entirely while the endpoints differ completely.",
    "Histogram bins are fixed over the whole analysed span; extending the span "
    "changes historical divergence values.",
    "A single outlying value can move a sparse histogram enough to register as "
    "drift.",
]


@dataclass
class DriftConfig:
    min_js: float = 0.25

    def as_dict(self) -> dict[str, float]:
        return {"min_js": self.min_js}


def detect(
    store: ArtifactStore,
    drift_series: FeatureSeries,
    baseline: Baseline | None = None,
    config: DriftConfig | None = None,
) -> list[Pattern]:
    config = config or DriftConfig()
    patterns: list[Pattern] = []
    for feature in drift_series.features:
        js = feature.value
        if js is None or js < config.min_js:
            continue
        inputs = [feature.ref(role="drift_statistic")]
        if baseline is not None:
            inputs.append(baseline.ref(role="baseline"))
        pattern = Pattern(
            provenance=Provenance(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                inputs=inputs,
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=float(min(0.85, js)),
                basis=(
                    f"Jensen-Shannon divergence {js:.3f} bits taken directly as "
                    "confidence, capped at 0.85; no null distribution for JS under "
                    "finite samples is simulated, so small-sample windows inflate it"
                ),
                calibrated=False,
            ),
            target_id=drift_series.target_id,
            pattern_type=PatternType.DRIFT,
            channel=drift_series.channel,
            feature_name=drift_series.name,
            window_start=feature.window_start,
            window_end=feature.window_end,
            description=(
                f"value distribution diverged from the previous window "
                f"(JS = {js:.3f} bits)"
            ),
            detection=DetectionRecord(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters=config.as_dict(),
                statistic=float(js),
                statistic_name="jensen_shannon_bits",
                threshold=config.min_js,
                limitations=LIMITATIONS,
            ),
            measurements={"js_bits": float(js)},
        )
        store.put(pattern)
        patterns.append(pattern)
    return patterns
