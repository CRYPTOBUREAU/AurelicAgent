"""Construction of a first-generation behavioral fingerprint.

The fingerprint aggregates artifacts that already exist; it computes nothing
new and claims nothing new.  It is therefore a *lateral* artifact, sitting at
the level of its highest input (normally O3, because it includes transition
history) rather than being promoted for being a summary.

Observability is not decoration here.  A fingerprint built over 20% coverage
and one built over 95% coverage are not comparable on equal terms, and
:mod:`pbi.fingerprint.compare` reads this record to decide what it is allowed
to say.
"""

from __future__ import annotations

import numpy as np

from ..models import (
    AnomalyProfile,
    Artifact,
    BehavioralFingerprint,
    DependencyEdge,
    DriftProfile,
    EntropyProfile,
    Observability,
    ObservationGap,
    Pattern,
    PatternType,
    Provenance,
    Relationship,
    StateTransition,
    SynchronizationProfile,
    RecurrenceProfile,
    ResponseDistribution,
    TemporalSignature,
    TransitionHistoryEntry,
    Uncertainty,
    Unknown,
    UnknownCode,
)
from ..features import FeatureBundle
from ..features import numeric as num
from ..provenance import ArtifactStore

METHOD = "fingerprint.build"
METHOD_VERSION = "1.0.0"
FINGERPRINT_VERSION = "1.0.0"


def _median_of(bundle: FeatureBundle, channel: str, name: str) -> float | None:
    series = bundle.get(channel, name)
    if series is None:
        return None
    values = [f.value for f in series.features if f.value is not None]
    return num.median(values) if values else None


def _feature_ids(bundle: FeatureBundle, channel: str, names: list[str]) -> list[str]:
    ids: list[str] = []
    for name in names:
        series = bundle.get(channel, name)
        if series is not None:
            ids.extend(f.id for f in series.features)
    return sorted(ids)


def build_observability(
    observations: list,
    window: tuple[float, float],
    nominal_interval_s: float | None = None,
    gap_factor: float = 4.0,
) -> Observability:
    """Describe what the sensors could have seen over ``window``.

    Coverage is estimated as the fraction of the window not inside a gap,
    where a gap is an inter-observation interval longer than ``gap_factor``
    times the median interval.  This is a crude estimator and it is the number
    every downstream confidence is implicitly conditioned on, which is why it
    is recorded on the artifact rather than computed on demand.
    """
    start, end = window
    span = max(end - start, 1e-9)
    times = sorted(o.timestamp for o in observations)
    channels = sorted({o.channel for o in observations})
    sensors = sorted({o.sensor_id for o in observations})
    if len(times) < 2:
        return Observability(
            window_start=start,
            window_end=end,
            sensors=sensors,
            channels=channels,
            coverage_fraction=0.0,
            nominal_sampling_interval_s=nominal_interval_s,
            gaps=[ObservationGap(start=start, end=end)],
            limitations=["fewer than two observations; coverage is undefined"],
        )

    intervals = np.diff(np.asarray(times, dtype=float))
    median_interval = float(np.median(intervals))
    threshold = gap_factor * median_interval
    gaps = [
        ObservationGap(start=float(t0), end=float(t1), reason="interval exceeds gap threshold")
        for t0, t1, delta in zip(times[:-1], times[1:], intervals)
        if delta > threshold
    ]
    gap_time = sum(g.end - g.start for g in gaps)
    leading = max(0.0, times[0] - start)
    trailing = max(0.0, end - times[-1])
    coverage = max(0.0, min(1.0, 1.0 - (gap_time + leading + trailing) / span))

    return Observability(
        window_start=start,
        window_end=end,
        sensors=sensors,
        channels=channels,
        coverage_fraction=coverage,
        nominal_sampling_interval_s=nominal_interval_s,
        observed_sampling_interval_s=median_interval,
        gaps=gaps,
        blind_spots=[
            "behavior on channels no sensor reports is entirely unobserved",
            "behavior faster than the observed sampling interval is unresolvable",
        ],
        limitations=[
            f"coverage estimated from a {gap_factor}x median-interval gap rule",
            "coverage says nothing about whether the sensor reports faithfully",
        ],
    )


def build(
    store: ArtifactStore,
    target_id: str,
    channel: str,
    bundle: FeatureBundle,
    patterns: list[Pattern],
    relationships: list[Relationship],
    transitions: list[StateTransition],
    observability: Observability,
    window: tuple[float, float],
    extra_unknowns: list[Unknown] | None = None,
) -> BehavioralFingerprint:
    """Assemble the fingerprint for one target and channel."""
    anomalies = [p for p in patterns if p.pattern_type is PatternType.ANOMALY]
    periodicities = [p for p in patterns if p.pattern_type is PatternType.PERIODICITY]
    motifs = [p for p in patterns if p.pattern_type is PatternType.RECURRENCE_MOTIF]
    drifts = [p for p in patterns if p.pattern_type is PatternType.DRIFT]

    n_windows = max(1, len(bundle.windows))

    temporal = TemporalSignature(
        event_rate_per_s=_median_of(bundle, channel, "event_rate"),
        mean_inter_event_interval_s=_median_of(bundle, channel, "mean_iei"),
        inter_event_cv=_median_of(bundle, channel, "iei_cv"),
        jitter_s=_median_of(bundle, channel, "iei_jitter_s"),
        dominant_period_s=_median_of(bundle, channel, "spectral_period_s"),
        period_strength=_median_of(bundle, channel, "spectral_peak_ratio"),
        burst_density=_median_of(bundle, channel, "burst_density"),
        source_feature_ids=_feature_ids(
            bundle, channel,
            ["event_rate", "mean_iei", "iei_cv", "iei_jitter_s",
             "spectral_period_s", "spectral_peak_ratio", "burst_density"],
        ),
    )

    q25 = _median_of(bundle, channel, "value_q25")
    q75 = _median_of(bundle, channel, "value_q75")
    mean_v = _median_of(bundle, channel, "value_mean")
    median_v = _median_of(bundle, channel, "value_median")
    std_v = _median_of(bundle, channel, "value_std")
    response = ResponseDistribution(
        mean=mean_v,
        std=std_v,
        median=median_v,
        iqr=None if q25 is None or q75 is None else q75 - q25,
        q05=q25,
        q95=q75,
        skew_proxy=(
            None
            if mean_v is None or median_v is None or not std_v
            else (mean_v - median_v) / std_v
        ),
        source_feature_ids=_feature_ids(
            bundle, channel,
            ["value_mean", "value_std", "value_median", "value_q25", "value_q75"],
        ),
    )

    recurrence = RecurrenceProfile(
        motif_count=int(_median_of(bundle, channel, "motif_count") or 0),
        top_motifs=[],
        motif_coverage=_median_of(bundle, channel, "motif_coverage"),
        mean_recurrence_interval_s=_median_of(bundle, channel, "recurrence_interval_s"),
        source_pattern_ids=sorted(p.id for p in motifs),
    )

    entropy = EntropyProfile(
        value_entropy_bits=_median_of(bundle, channel, "value_entropy_bits"),
        interval_entropy_bits=None,
        normalized_entropy=None,
        n_bins=0,
        source_feature_ids=_feature_ids(bundle, channel, ["value_entropy_bits"]),
    )

    strongest = max(
        relationships, key=lambda r: abs(r.coefficient), default=None
    )
    synchronization = SynchronizationProfile(
        max_abs_correlation=abs(strongest.coefficient) if strongest else None,
        best_lag_s=strongest.lag_s if strongest else None,
        synchronized_pairs=sorted(f"{r.left}~{r.right}" for r in relationships),
        source_relationship_ids=sorted(r.id for r in relationships),
    )

    anomaly_profile = AnomalyProfile(
        anomaly_count=len(anomalies),
        anomaly_rate=len({a.window_start for a in anomalies}) / n_windows,
        max_severity=max(
            (abs(float(a.measurements.get("robust_z") or 0.0)) for a in anomalies),
            default=None,
        ),
        source_pattern_ids=sorted(a.id for a in anomalies),
    )

    history = [
        TransitionHistoryEntry(
            time=t.time,
            from_label=t.from_label,
            to_label=t.to_label,
            transition_id=t.id,
        )
        for t in sorted(transitions, key=lambda t: (t.time, t.id))
    ]

    dependency = [
        DependencyEdge(
            source=r.left,
            target=r.right,
            relation=(
                "COVARIES_WITH" if abs(r.lag_s) < 1e-9
                else ("LEADS_BY" if r.lag_s > 0 else "LAGS_BY")
            ),
            strength=abs(r.coefficient),
            lag_s=abs(r.lag_s),
            relationship_id=r.id,
        )
        for r in sorted(relationships, key=lambda r: r.id)
    ]

    drift = DriftProfile(
        drift_detected=bool(drifts),
        max_drift_statistic=max(
            (float(d.measurements.get("js_bits") or 0.0) for d in drifts), default=None
        ),
        drifting_features=sorted({d.feature_name for d in drifts}),
        source_pattern_ids=sorted(d.id for d in drifts),
    )

    unknowns = list(extra_unknowns or [])
    if observability.coverage_fraction < 0.75:
        unknowns.append(
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement=(
                    f"observational coverage is {observability.coverage_fraction:.0%}; "
                    "behavior inside the gaps is unrepresented in this fingerprint"
                ),
                blocking_factors=[f"{len(observability.gaps)} observation gap(s)"],
                resolved_by=["continuous observation over the window"],
            )
        )
    if not periodicities:
        unknowns.append(
            Unknown(
                code=UnknownCode.UNKNOWN,
                statement="no periodicity was established for this channel",
                blocking_factors=["spectral and interval evidence did not agree"],
                resolved_by=["a longer window", "denser sampling"],
            )
        )

    inputs: list[Artifact] = []
    for name in (
        "event_rate", "mean_iei", "iei_cv", "iei_jitter_s", "spectral_period_s",
        "spectral_peak_ratio", "burst_density", "value_mean", "value_std",
        "value_median", "value_q25", "value_q75", "value_entropy_bits",
        "motif_count", "motif_coverage", "recurrence_interval_s", "drift_js",
    ):
        series = bundle.get(channel, name)
        if series is not None:
            inputs.extend(series.features)
    inputs.extend(patterns)
    inputs.extend(relationships)
    inputs.extend(transitions)

    confidence_terms = [
        observability.coverage_fraction,
        1.0 if temporal.event_rate_per_s is not None else 0.0,
        1.0 if response.mean is not None else 0.0,
    ]
    fingerprint = BehavioralFingerprint(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={"channel": channel, "fingerprint_version": FINGERPRINT_VERSION},
            inputs=[a.ref(role="profile_source") for a in inputs],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=float(sum(confidence_terms) / len(confidence_terms)),
            basis=(
                "mean of observational coverage and the fraction of profile groups "
                "that could be populated; this measures how complete the description "
                "is, not how correct any inference from it would be"
            ),
            calibrated=False,
            caveats=[
                "a complete fingerprint of a poorly observed target is still a "
                "fingerprint of what was observed"
            ],
        ),
        target_id=target_id,
        fingerprint_version=FINGERPRINT_VERSION,
        window_start=window[0],
        window_end=window[1],
        temporal_signature=temporal,
        response_distribution=response,
        recurrence_profile=recurrence,
        entropy_profile=entropy,
        synchronization_profile=synchronization,
        anomaly_profile=anomaly_profile,
        transition_history=history,
        dependency_graph=dependency,
        drift_profile=drift,
        observability=observability,
        evidence_artifact_ids=sorted(a.id for a in inputs),
        unknowns=unknowns,
    )
    store.put(fingerprint)
    return fingerprint
