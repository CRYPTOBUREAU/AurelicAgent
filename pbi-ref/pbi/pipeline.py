"""The PBI analytical pipeline, end to end.

    INGEST -> VALIDATE -> NORMALIZE -> FEATURES -> BASELINE -> DETECTION
      -> CHANGE POINTS -> STATE -> HYPOTHESES -> EVIDENCE -> FALSIFICATION
      -> ADJUDICATION -> FINGERPRINT -> ASSESSMENT

:func:`run` takes *records* — plain dictionaries — and nothing else.  There is
no parameter through which ground truth, regime labels or scenario metadata
can enter, which is what makes the blind evaluation blind by construction
rather than by convention.

Stage ordering is fixed and one-directional.  No stage reads an artifact
produced by a later stage, so the epistemic ladder is climbed exactly once and
in one direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import baseline as baseline_mod
from . import changepoint as changepoint_mod
from . import detection
from . import features as features_mod
from . import fingerprint as fingerprint_mod
from . import hypothesis as hypothesis_mod
from .assessment import build as build_assessment
from .evidence import attach
from .models import (
    Baseline,
    BehavioralFingerprint,
    BehavioralRegime,
    BehavioralState,
    ChangePoint,
    FalsificationEvaluation,
    Hypothesis,
    HypothesisSet,
    Observability,
    Observation,
    Pattern,
    PBIAssessment,
    Relationship,
    Sensor,
    StateTransition,
    Target,
    Unknown,
    UnknownCode,
)
from .observation import IngestReport, ValidationPolicy, ingest, normalize
from .provenance import ArtifactStore, ProvenanceGraph
from .state import StateConfig
from .state import estimate as estimate_state


@dataclass
class PipelineConfig:
    """Every parameter that affects the output, in one place.

    The whole object is recorded in the assessment's provenance, so two runs
    that disagree can be diffed on configuration before anyone argues about
    the data.
    """

    features: features_mod.FeatureConfig = field(default_factory=features_mod.FeatureConfig)
    baseline: baseline_mod.BaselineConfig = field(default_factory=baseline_mod.BaselineConfig)
    anomaly: detection.AnomalyConfig = field(default_factory=detection.AnomalyConfig)
    periodicity: detection.PeriodicityConfig = field(default_factory=detection.PeriodicityConfig)
    recurrence: detection.RecurrenceConfig = field(default_factory=detection.RecurrenceConfig)
    relational: detection.RelationalConfig = field(default_factory=detection.RelationalConfig)
    drift: detection.DriftConfig = field(default_factory=detection.DriftConfig)
    changepoint: changepoint_mod.ChangePointConfig = field(
        default_factory=changepoint_mod.ChangePointConfig
    )
    state: StateConfig = field(default_factory=StateConfig)
    hypothesis: hypothesis_mod.HypothesisConfig = field(
        default_factory=hypothesis_mod.HypothesisConfig
    )
    adjudication: hypothesis_mod.AdjudicationConfig = field(
        default_factory=hypothesis_mod.AdjudicationConfig
    )
    validation: ValidationPolicy = field(default_factory=ValidationPolicy)

    #: feature series subjected to baselines, anomaly and change-point detection
    monitored_features: tuple[str, ...] = (
        "event_rate",
        "value_mean",
        "iei_cv",
        "value_entropy_bits",
    )
    baseline_fit_fraction: float = 0.35
    normalize_unit_scale: dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Everything the pipeline produced, kept as typed lists."""

    target: Target
    ingest_report: IngestReport
    observations: list[Observation] = field(default_factory=list)
    bundle: features_mod.FeatureBundle | None = None
    baselines: list[Baseline] = field(default_factory=list)
    patterns: list[Pattern] = field(default_factory=list)
    changepoints: list[ChangePoint] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    regimes: list[BehavioralRegime] = field(default_factory=list)
    states: list[BehavioralState] = field(default_factory=list)
    transitions: list[StateTransition] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    hypothesis_sets: list[HypothesisSet] = field(default_factory=list)
    evaluations: list[FalsificationEvaluation] = field(default_factory=list)
    fingerprint: BehavioralFingerprint | None = None
    assessment: PBIAssessment | None = None
    observability: Observability | None = None
    unknowns: list[Unknown] = field(default_factory=list)
    primary_channel: str = ""

    def summary(self) -> str:
        return (
            f"observations={len(self.observations)} patterns={len(self.patterns)} "
            f"changepoints={len(self.changepoints)} states={len(self.states)} "
            f"hypotheses={len(self.hypotheses)} sets={len(self.hypothesis_sets)} "
            f"unknowns={len(self.assessment.unknowns) if self.assessment else 0}"
        )


def _median_period(bundle: features_mod.FeatureBundle, channel: str) -> float | None:
    """Median detected period for a channel, or None if it has no rhythm."""
    series = bundle.get(channel, "spectral_period_s")
    if series is None:
        return None
    values = sorted(f.value for f in series.features if f.value is not None)
    if not values:
        return None
    return float(values[len(values) // 2])


def ingest_stage(
    store: ArtifactStore,
    records: list[dict[str, Any]],
    target: Target,
    sensors: dict[str, Sensor] | None = None,
    config: PipelineConfig | None = None,
) -> IngestReport:
    """INGEST -> VALIDATE -> NORMALIZE, persisted and independently runnable."""
    config = config or PipelineConfig()
    sensors = sensors or {}
    store.put_entity(target)
    for sensor in sensors.values():
        store.put_entity(sensor)
    report = ingest(store, records, target, sensors, config.validation)
    if report.accepted:
        normalize(store, report.accepted, config.normalize_unit_scale)
    return report


def run(
    store: ArtifactStore,
    records: list[dict[str, Any]],
    target: Target,
    sensors: dict[str, Sensor] | None = None,
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Execute the full pipeline over raw records."""
    config = config or PipelineConfig()
    sensors = sensors or {}
    report = ingest_stage(store, records, target, sensors, config)
    if not report.accepted:
        result = PipelineResult(target=target, ingest_report=report)
        result.unknowns.append(
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement="no record survived validation",
                blocking_factors=[r.detail for r in report.rejected[:5]],
                resolved_by=["records conforming to the declared validation policy"],
            )
        )
        return result
    observations = store.analysis_observations(target.id)
    return analyze(store, observations, target, sensors, config, report)


def analyze(
    store: ArtifactStore,
    observations: list[Observation],
    target: Target,
    sensors: dict[str, Sensor] | None = None,
    config: PipelineConfig | None = None,
    report: IngestReport | None = None,
) -> PipelineResult:
    """FEATURES -> ... -> ASSESSMENT over an already-ingested O0 layer."""
    config = config or PipelineConfig()
    sensors = sensors or {}
    graph = ProvenanceGraph(store)
    result = PipelineResult(target=target, ingest_report=report or IngestReport())
    result.observations = observations

    if not observations:
        result.unknowns.append(
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement="no observations are available for this target",
                blocking_factors=["the store holds no effective observations"],
                resolved_by=["ingesting records for this target"],
            )
        )
        return result

    window = (
        min(o.timestamp for o in observations),
        max(o.timestamp for o in observations),
    )

    # -- features ----------------------------------------------------------
    bundle = features_mod.extract(store, observations, target.id, config.features)
    result.bundle = bundle
    if not bundle.features:
        result.unknowns.append(
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement="feature extraction produced nothing",
                blocking_factors=["too few observations per window"],
                resolved_by=["a wider feature window", "denser observations"],
            )
        )
        return result

    channel_counts = {
        channel: sum(1 for o in observations if o.channel == channel)
        for channel in bundle.channels()
    }
    primary = max(channel_counts, key=lambda c: (channel_counts[c], c))
    result.primary_channel = primary

    # -- baselines and detection -------------------------------------------
    patterns: list[Pattern] = []
    changepoints: list[ChangePoint] = []
    baselines: list[Baseline] = []

    for channel in bundle.channels():
        for name in config.monitored_features:
            series = bundle.get(channel, name)
            if series is None:
                continue
            historical = baseline_mod.fit_historical(
                store, series, config.baseline_fit_fraction, config.baseline
            )
            if historical is None:
                continue
            baselines.append(historical)
            patterns.extend(
                detection.anomaly.detect(store, series, historical, config.anomaly)
            )
            changepoints.extend(
                changepoint_mod.detect(store, series, config.changepoint)
            )

        ratio = bundle.get(channel, "spectral_peak_ratio")
        period = bundle.get(channel, "spectral_period_s")
        cv = bundle.get(channel, "iei_cv")
        if ratio and period and cv:
            patterns.extend(
                detection.periodicity.detect_periodicity(
                    store, ratio, period, cv, config.periodicity
                )
            )

        coverage = bundle.get(channel, "motif_coverage")
        interval = bundle.get(channel, "recurrence_interval_s")
        if coverage and interval:
            patterns.extend(
                detection.periodicity.detect_recurrence(
                    store, coverage, interval, config.recurrence
                )
            )

        burst = bundle.get(channel, "burst_density")
        if burst:
            patterns.extend(
                detection.periodicity.detect_bursts(store, burst, config.recurrence)
            )

        drift_series = bundle.get(channel, "drift_js")
        if drift_series:
            patterns.extend(detection.drift.detect(store, drift_series, None, config.drift))

    result.baselines = baselines
    result.patterns = patterns
    result.changepoints = changepoints

    # -- relationships (O1 covariation -> O2 relationship) -----------------
    relationships: list[Relationship] = []
    channels = bundle.channels()
    if len(channels) > 1:
        value_series = {
            channel: bundle.get(channel, "value_mean")
            for channel in channels
            if bundle.get(channel, "value_mean") is not None
        }
        for i, left_channel in enumerate(sorted(value_series)):
            for right_channel in sorted(value_series)[i + 1 :]:
                left = value_series[left_channel]
                right = value_series[right_channel]
                covariation = detection.relational.detect_covariation(
                    store, left, right, config.relational  # type: ignore[arg-type]
                )
                if covariation is None:
                    continue
                controls = {
                    name: series
                    for name, series in value_series.items()
                    if name not in (left_channel, right_channel)
                }
                relationships.append(
                    detection.relational.promote_to_relationship(
                        store, covariation, left, right, controls, config.relational  # type: ignore[arg-type]
                    )
                )
                patterns.append(covariation)

        # event-level synchrony, which the value-series correlation above
        # cannot see: two streams can fire together without their per-window
        # magnitudes covarying at all
        periods = {
            channel: _median_period(bundle, channel) for channel in channels
        }
        for left_channel in channels:
            for right_channel in channels:
                if left_channel == right_channel:
                    continue
                sync_series = bundle.get(left_channel, f"synchrony_with_{right_channel}")
                rate_series = bundle.get(right_channel, "event_rate")
                if sync_series is None or rate_series is None:
                    continue
                synchrony = detection.relational.detect_synchrony(
                    store,
                    sync_series,
                    rate_series,
                    config.features.synchrony_tolerance_s,
                    config.relational,
                )
                if synchrony is None:
                    continue
                patterns.append(synchrony)
                relationships.append(
                    detection.relational.promote_synchronization(
                        store,
                        synchrony,
                        periods.get(left_channel),
                        periods.get(right_channel),
                    )
                )
    result.relationships = relationships

    # -- state -------------------------------------------------------------
    series_map = {
        name: series
        for name, series in (
            (name, bundle.get(primary, name)) for name in config.state.state_features
        )
        if series is not None
    }
    channel_changepoints = [cp for cp in changepoints if cp.channel == primary]
    channel_patterns = [p for p in patterns if p.channel == primary]
    state_result = estimate_state(
        store,
        series_map,
        channel_changepoints,
        channel_patterns,
        target.id,
        config.state,
    )
    result.regimes = state_result.regimes
    result.states = state_result.states
    result.transitions = state_result.transitions
    if state_result.unknown is not None:
        result.unknowns.append(state_result.unknown)

    # -- hypotheses --------------------------------------------------------
    generation = hypothesis_mod.generate(
        store,
        target.id,
        state_result.states,
        state_result.transitions,
        channel_changepoints,
        channel_patterns,
        config.hypothesis,
    )
    result.hypotheses = generation.hypotheses
    by_label = {h.label: h for h in generation.hypotheses}

    for proposal in generation.proposals:
        hypothesis = by_label.get(proposal.hypothesis_label)
        if hypothesis is None:
            continue
        attach(
            store,
            graph,
            hypothesis,
            proposal.source,
            proposal.polarity,
            proposal.weight,
            proposal.rationale,
        )

    context = hypothesis_mod.FalsificationContext(
        changepoints=channel_changepoints,
        states=state_result.states,
        patterns=channel_patterns,
        observations=observations,
        relationships=relationships,
        windows=bundle.windows,
    )
    evaluations: list[FalsificationEvaluation] = []
    for hypothesis in sorted(generation.hypotheses, key=lambda h: h.label):
        evals, _ = hypothesis_mod.evaluate(store, graph, hypothesis, context)
        evaluations.extend(evals)
    result.evaluations = evaluations

    hypothesis_sets: list[HypothesisSet] = []
    for family in sorted(generation.families):
        members = [by_label[label] for label in generation.families[family] if label in by_label]
        if not members:
            continue
        hypothesis_set, _, _ = hypothesis_mod.adjudicate_family(
            store, graph, target.id, family, members, evaluations, config.adjudication
        )
        hypothesis_sets.append(hypothesis_set)
    result.hypothesis_sets = hypothesis_sets

    # -- fingerprint -------------------------------------------------------
    sensor = next(iter(sensors.values()), None)
    observability = fingerprint_mod.build_observability(
        [o for o in observations if o.channel == primary],
        window,
        sensor.nominal_sampling_interval_s if sensor else None,
    )
    result.observability = observability

    fingerprint = fingerprint_mod.build(
        store,
        target.id,
        primary,
        bundle,
        [p for p in patterns if p.channel == primary],
        relationships,
        state_result.transitions,
        observability,
        window,
        extra_unknowns=result.unknowns,
    )
    result.fingerprint = fingerprint

    # -- assessment --------------------------------------------------------
    result.assessment = build_assessment(
        store,
        graph,
        target.id,
        window,
        observations,
        observability,
        patterns,
        changepoints,
        relationships,
        state_result.regimes,
        state_result.states,
        state_result.transitions,
        generation.hypotheses,
        hypothesis_sets,
        evaluations,
        fingerprint,
        extra_unknowns=result.unknowns,
    )
    return result
