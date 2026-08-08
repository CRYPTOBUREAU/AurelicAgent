"""Behavioral fingerprints and their comparison.

A fingerprint here is a *structured behavioral description*, never a hash.
PBI-ARCH-001 §17 is explicit about this and the reason is operational: a hash
can only answer "same or different", while an analyst needs to know *which*
part of the behavior matched and how well that part was observed.

Every profile therefore carries the ids of the artifacts it summarises, and
the fingerprint as a whole carries an :class:`Observability` record, because
two fingerprints computed under different coverage are not comparable on equal
terms and the comparison routine needs to be able to say so.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from .base import Artifact, Frozen, Observability, Unknown
from .epistemics import DerivationMode, EpistemicLevel


class TemporalSignature(Frozen):
    """Rate, rhythm and regularity."""

    event_rate_per_s: float | None = None
    mean_inter_event_interval_s: float | None = None
    inter_event_cv: float | None = None
    jitter_s: float | None = None
    dominant_period_s: float | None = None
    period_strength: float | None = None
    burst_density: float | None = None
    source_feature_ids: list[str] = Field(default_factory=list)


class ResponseDistribution(Frozen):
    """The shape of the observed value distribution."""

    mean: float | None = None
    std: float | None = None
    median: float | None = None
    iqr: float | None = None
    q05: float | None = None
    q95: float | None = None
    skew_proxy: float | None = None
    source_feature_ids: list[str] = Field(default_factory=list)


class RecurrenceProfile(Frozen):
    motif_count: int = 0
    top_motifs: list[str] = Field(default_factory=list)
    motif_coverage: float | None = None
    mean_recurrence_interval_s: float | None = None
    source_pattern_ids: list[str] = Field(default_factory=list)


class EntropyProfile(Frozen):
    value_entropy_bits: float | None = None
    interval_entropy_bits: float | None = None
    normalized_entropy: float | None = None
    n_bins: int = 0
    source_feature_ids: list[str] = Field(default_factory=list)


class SynchronizationProfile(Frozen):
    max_abs_correlation: float | None = None
    best_lag_s: float | None = None
    synchronized_pairs: list[str] = Field(default_factory=list)
    source_relationship_ids: list[str] = Field(default_factory=list)


class AnomalyProfile(Frozen):
    anomaly_count: int = 0
    anomaly_rate: float | None = None
    max_severity: float | None = None
    source_pattern_ids: list[str] = Field(default_factory=list)


class TransitionHistoryEntry(Frozen):
    time: float
    from_label: str
    to_label: str
    transition_id: str


class DependencyEdge(Frozen):
    """One edge of the fingerprint's dependency graph.

    ``relation`` is always an observed statistical dependence.  The field name
    is *dependency*, not *causation*, and there is no field in which a causal
    direction could be stored.
    """

    source: str
    target: str
    relation: Literal["COVARIES_WITH", "LEADS_BY", "LAGS_BY"]
    strength: float
    lag_s: float = 0.0
    relationship_id: str


class DriftProfile(Frozen):
    drift_detected: bool = False
    max_drift_statistic: float | None = None
    drifting_features: list[str] = Field(default_factory=list)
    source_pattern_ids: list[str] = Field(default_factory=list)


class BehavioralFingerprint(Artifact):
    """A structured, comparable description of observed behavior."""

    KIND: ClassVar[str] = "BehavioralFingerprint"
    LEVEL: ClassVar[EpistemicLevel | None] = None  # lateral over its inputs
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "fp"

    target_id: str
    fingerprint_version: str = "1.0.0"
    window_start: float
    window_end: float

    temporal_signature: TemporalSignature
    response_distribution: ResponseDistribution
    recurrence_profile: RecurrenceProfile
    entropy_profile: EntropyProfile
    synchronization_profile: SynchronizationProfile
    anomaly_profile: AnomalyProfile
    transition_history: list[TransitionHistoryEntry] = Field(default_factory=list)
    dependency_graph: list[DependencyEdge] = Field(default_factory=list)
    drift_profile: DriftProfile

    observability: Observability
    #: ids of the artifacts that constitute the fingerprint's evidence
    evidence_artifact_ids: list[str] = Field(default_factory=list)
    unknowns: list[Unknown] = Field(default_factory=list)


class ProfileComparison(Frozen):
    profile: str
    similarity: float
    shared_features: list[str] = Field(default_factory=list)
    distinct_features: list[str] = Field(default_factory=list)
    comparable: bool = True
    note: str = ""


class FingerprintComparison(Artifact):
    """A per-profile comparison of two fingerprints.

    ``causal_claim`` is a ``Literal["NONE"]``: the schema has no way to record
    that similarity implies shared origin, because it does not.  Two processes
    with identical fingerprints are two processes with identical fingerprints,
    and the adversarial mimicry test exists to keep that fact in view.
    """

    KIND: ClassVar[str] = "FingerprintComparison"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "fpc"

    left_fingerprint_id: str
    right_fingerprint_id: str
    overall_similarity: float
    divergence: float
    profiles: list[ProfileComparison]
    shared_features: list[str] = Field(default_factory=list)
    distinct_features: list[str] = Field(default_factory=list)
    observability_limitations: list[str] = Field(default_factory=list)
    causal_claim: Literal["NONE"] = "NONE"
    identity_claim: Literal["NONE"] = "NONE"
    interpretation_caveat: str = (
        "Fingerprint similarity is a statement about observed behavior only. "
        "It does not establish common causation, common identity, or common "
        "operator, and this implementation cannot be made to assert that it does."
    )
