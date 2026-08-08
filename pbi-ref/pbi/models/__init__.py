"""Canonical PBI data model (PBI-SCHEMA-001 as implemented by PBI-REF-001)."""

from .assessment import (
    CompetingSetSummary,
    ConfidenceSection,
    DetectedItem,
    HypothesisSummary,
    InferredItem,
    ObservedSection,
    PBIAssessment,
    ProvenanceSection,
)
from .base import (
    Artifact,
    Assumption,
    Frozen,
    Identifiability,
    IdentifiabilityStatus,
    InputRef,
    Observability,
    ObservationGap,
    Provenance,
    Supersession,
    Uncertainty,
    Unknown,
    UnknownCode,
)
from .core import (
    Baseline,
    BaselineKind,
    BehavioralRegime,
    BehavioralState,
    ChangePoint,
    ConfoundingCheck,
    ContaminationReport,
    DetectionRecord,
    DistributionSummary,
    Feature,
    FeatureFamily,
    FeatureSeries,
    InvalidationReason,
    NormalizedObservation,
    Observation,
    ObservationInvalidation,
    Pattern,
    PatternType,
    Relationship,
    RelationshipType,
    Sensor,
    StateCandidate,
    StateTransition,
    Target,
)
from .epistemics import DerivationMode, EpistemicLevel, check_derivation, explain_level
from .fingerprint import (
    AnomalyProfile,
    BehavioralFingerprint,
    DependencyEdge,
    DriftProfile,
    EntropyProfile,
    FingerprintComparison,
    ProfileComparison,
    RecurrenceProfile,
    ResponseDistribution,
    SynchronizationProfile,
    TemporalSignature,
    TransitionHistoryEntry,
)
from .hypothesis import (
    Adjudication,
    Attribution,
    Conclusion,
    DiscriminatingObservation,
    Evidence,
    EvidencePolarity,
    FalsificationCondition,
    FalsificationEvaluation,
    Hypothesis,
    HypothesisRevision,
    HypothesisSet,
    HypothesisStatus,
    PredicateKind,
)

#: Every persisted artifact type, keyed by KIND.  Used by the store to rehydrate
#: rows and by schemas/generate.py to emit JSON Schema.
ARTIFACT_TYPES: dict[str, type[Artifact]] = {
    cls.KIND: cls
    for cls in (
        Observation,
        NormalizedObservation,
        ObservationInvalidation,
        Feature,
        Baseline,
        Pattern,
        ChangePoint,
        Relationship,
        BehavioralRegime,
        BehavioralState,
        StateTransition,
        Hypothesis,
        Evidence,
        FalsificationEvaluation,
        HypothesisRevision,
        HypothesisSet,
        Attribution,
        Conclusion,
        BehavioralFingerprint,
        FingerprintComparison,
        PBIAssessment,
        Supersession,
    )
}

__all__ = sorted(
    [
        "ARTIFACT_TYPES",
        *[
            name
            for name in dir()
            if name[0].isupper() and not name.startswith("_")
        ],
    ]
)
