"""Fingerprint comparison.

Comparison reports similarity per profile, and refuses to say more.  The
warning at the bottom of every :class:`FingerprintComparison` is not boilerplate:
the fingerprint-collision and adversarial-mimicry benchmarks in
``experiments/adversarial.py`` exist to demonstrate, on data, that a similarity
of 0.95 is compatible with two unrelated generating processes and with one
process deliberately imitating another.

Profiles built under different observability are compared but flagged: a
profile whose inputs are missing on one side is reported as not comparable
rather than scored as different, because "we could not see it" and "it was
different" are distinct findings.
"""

from __future__ import annotations

from typing import Any

from ..models import (
    BehavioralFingerprint,
    FingerprintComparison,
    ProfileComparison,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore

METHOD = "fingerprint.compare"
METHOD_VERSION = "1.0.0"

PROFILE_FIELDS: dict[str, tuple[str, ...]] = {
    "temporal_signature": (
        "event_rate_per_s",
        "mean_inter_event_interval_s",
        "inter_event_cv",
        "jitter_s",
        "dominant_period_s",
        "period_strength",
        "burst_density",
    ),
    "response_distribution": ("mean", "std", "median", "iqr", "skew_proxy"),
    "recurrence_profile": ("motif_count", "motif_coverage", "mean_recurrence_interval_s"),
    "entropy_profile": ("value_entropy_bits",),
    "synchronization_profile": ("max_abs_correlation", "best_lag_s"),
    "anomaly_profile": ("anomaly_count", "anomaly_rate", "max_severity"),
    "drift_profile": ("max_drift_statistic",),
}


def _scalar_similarity(a: float, b: float) -> float:
    """Scale-free similarity in [0, 1] for two magnitudes."""
    denom = max(abs(a), abs(b), 1e-9)
    return float(max(0.0, 1.0 - abs(a - b) / denom))


def _compare_profile(
    name: str, left: Any, right: Any, fields: tuple[str, ...]
) -> ProfileComparison:
    shared: list[str] = []
    distinct: list[str] = []
    scores: list[float] = []
    missing: list[str] = []

    for field_name in fields:
        a = getattr(left, field_name, None)
        b = getattr(right, field_name, None)
        if a is None or b is None:
            missing.append(field_name)
            continue
        similarity = _scalar_similarity(float(a), float(b))
        scores.append(similarity)
        (shared if similarity >= 0.85 else distinct).append(
            f"{name}.{field_name} ({float(a):.4g} vs {float(b):.4g})"
        )

    comparable = bool(scores)
    return ProfileComparison(
        profile=name,
        similarity=float(sum(scores) / len(scores)) if scores else 0.0,
        shared_features=shared,
        distinct_features=distinct,
        comparable=comparable,
        note=(
            f"{len(missing)} field(s) undefined on at least one side and excluded: "
            + ", ".join(missing)
            if missing
            else "all fields defined on both sides"
        ),
    )


def compare(
    store: ArtifactStore,
    left: BehavioralFingerprint,
    right: BehavioralFingerprint,
) -> FingerprintComparison:
    """Compare two fingerprints profile by profile."""
    profiles = [
        _compare_profile(name, getattr(left, name), getattr(right, name), fields)
        for name, fields in PROFILE_FIELDS.items()
    ]
    comparable = [p for p in profiles if p.comparable]
    overall = float(sum(p.similarity for p in comparable) / len(comparable)) if comparable else 0.0

    limitations: list[str] = []
    coverage_gap = abs(
        left.observability.coverage_fraction - right.observability.coverage_fraction
    )
    if coverage_gap > 0.15:
        limitations.append(
            f"observational coverage differs by {coverage_gap:.0%} "
            f"({left.observability.coverage_fraction:.0%} vs "
            f"{right.observability.coverage_fraction:.0%}); the less-observed side "
            "has fewer opportunities to differ"
        )
    if len(comparable) < len(profiles):
        limitations.append(
            f"{len(profiles) - len(comparable)} profile(s) could not be compared at all"
        )
    if left.observability.channels != right.observability.channels:
        limitations.append(
            "the two fingerprints were built over different channel sets"
        )
    left_window = left.window_end - left.window_start
    right_window = right.window_end - right.window_start
    if left_window > 0 and abs(left_window - right_window) / left_window > 0.2:
        limitations.append(
            f"observation windows differ in length ({left_window:.0f}s vs "
            f"{right_window:.0f}s)"
        )

    comparison = FingerprintComparison(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={"profiles": sorted(PROFILE_FIELDS)},
            inputs=[left.ref(role="left_fingerprint"), right.ref(role="right_fingerprint")],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=float(len(comparable) / max(len(profiles), 1)),
            basis=(
                f"{len(comparable)} of {len(profiles)} profiles were comparable; "
                "this expresses the completeness of the comparison, not the strength "
                "of any conclusion drawn from it"
            ),
            calibrated=False,
            caveats=[
                "similarity is not evidence of common origin",
                "a mimicking process is designed to score highly here",
            ],
        ),
        left_fingerprint_id=left.id,
        right_fingerprint_id=right.id,
        overall_similarity=overall,
        divergence=1.0 - overall,
        profiles=profiles,
        shared_features=sorted(f for p in profiles for f in p.shared_features),
        distinct_features=sorted(f for p in profiles for f in p.distinct_features),
        observability_limitations=limitations,
    )
    store.put(comparison)
    return comparison
