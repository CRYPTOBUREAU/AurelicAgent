"""Core PBI data objects: targets, sensors, observations, features, baselines,
patterns, change points, relationships, regimes and states.

Level assignments are argued in ``docs/deviations.md``; the two that differ
from a naive reading of PBI-ARCH-001 §9 are:

* a *covariation* (the number r = 0.87) is a measured pattern at **O1**, while
  a *relationship* (the claim that the covariation is not an artifact) is a
  distinct object at **O2**;
* a *behavioral regime* (a similarity class over segments) is at **O2**, while
  a *behavioral state* (the attribution of a latent regime to a time span) is
  at **O3**.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import Field, model_validator

from ..errors import SchemaViolation
from ..ids import make_id
from .base import Artifact, Frozen, Identifiability, Observability, Unknown
from .epistemics import DerivationMode, EpistemicLevel

# --------------------------------------------------------------------------
# registry entities
# --------------------------------------------------------------------------


class Entity(Frozen):
    """A declared (not observed, not derived) participant in the analysis."""

    id: str = ""

    def _identity_payload(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data.pop("id", None)
        return data

    @model_validator(mode="after")
    def _assign_id(self) -> "Entity":
        if not self.id:
            prefix = type(self).__name__[:3].lower()
            object.__setattr__(self, "id", make_id(prefix, self._identity_payload()))
        return self


class Target(Entity):
    """The system whose observable behavior is under analysis.

    A Target is a declaration by the analyst, not a finding.  It carries no
    confidence and no provenance chain because nothing was inferred to create
    it.
    """

    name: str
    description: str = ""
    #: free-form declared attributes; never used as ground truth by the pipeline
    attributes: dict[str, str] = Field(default_factory=dict)


class Sensor(Entity):
    """A source of observations, with its known limitations declared up front."""

    name: str
    modality: str
    nominal_sampling_interval_s: float | None = None
    #: multiplicative or additive error the sensor is known to introduce
    known_bias: str | None = None
    known_limitations: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# O0 — observations
# --------------------------------------------------------------------------


class Observation(Artifact):
    """An immutable record of what a sensor reported.

    The ``raw`` payload is retained verbatim so that the observation can be
    independently reconstructed from the artifact alone (self-audit Q1).  An
    Observation is never edited and never deleted; see
    :class:`ObservationInvalidation`.
    """

    KIND: ClassVar[str] = "Observation"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O0
    MODE: ClassVar[DerivationMode] = DerivationMode.ROOT
    ID_PREFIX: ClassVar[str] = "obs"

    target_id: str
    sensor_id: str
    timestamp: float
    channel: str
    value: float | None = None
    unit: str | None = None
    attributes: dict[str, str | float | bool] = Field(default_factory=dict)
    #: verbatim source record, for reconstruction
    raw: dict[str, Any] = Field(default_factory=dict)


class NormalizedObservation(Observation):
    """A unit- and timebase-normalised restatement of a raw Observation.

    Normalisation does not overwrite the raw record: this is a separate O0
    artifact whose provenance points back at the original.  Lateral, because
    normalising asserts nothing new.
    """

    KIND: ClassVar[str] = "NormalizedObservation"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O0
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "nobs"

    source_observation_id: str
    transformations: list[str] = Field(default_factory=list)


class InvalidationReason(str, Enum):
    SENSOR_FAULT = "SENSOR_FAULT"
    CLOCK_ERROR = "CLOCK_ERROR"
    DUPLICATE = "DUPLICATE"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    PROVENANCE_DISPUTED = "PROVENANCE_DISPUTED"
    EXTERNAL_CORRECTION = "EXTERNAL_CORRECTION"


class ObservationInvalidation(Artifact):
    """A claim that an Observation should not be used, recorded additively.

    The invalidated observation remains in the store forever.  Consumers ask
    the store for the *effective* observation set, which applies invalidations
    at read time; the raw history is always still there.
    """

    KIND: ClassVar[str] = "ObservationInvalidation"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O0
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "inv"

    target_id: str
    observation_id: str
    reason: InvalidationReason
    statement: str
    replacement_observation_id: str | None = None


# --------------------------------------------------------------------------
# O0D — derived measurement
# --------------------------------------------------------------------------


class FeatureFamily(str, Enum):
    TEMPORAL = "TEMPORAL"
    STATISTICAL = "STATISTICAL"
    RECURRENCE = "RECURRENCE"
    RELATIONAL = "RELATIONAL"
    DRIFT = "DRIFT"


class Feature(Artifact):
    """A number computed from observations over a window.

    A Feature asserts nothing about the target; it is arithmetic.  It is at
    O0D rather than O0 because it did not come off a sensor, and rather than
    O1 because it claims no structure.
    """

    KIND: ClassVar[str] = "Feature"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O0D
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "feat"

    target_id: str
    name: str
    family: FeatureFamily
    channel: str
    window_start: float
    window_end: float
    value: float | None
    unit: str | None = None
    n_observations: int = 0
    #: set when the window could not support the computation
    definition: str = ""

    @model_validator(mode="after")
    def _check_window(self) -> "Feature":
        if self.window_end < self.window_start:
            raise SchemaViolation(f"feature window reversed: {self.name}")
        if self.value is None and self.unknown is None:
            raise SchemaViolation(
                f"feature {self.name} has no value and no Unknown explaining why"
            )
        return self


class FeatureSeries(Frozen):
    """A runtime view over consecutive :class:`Feature` artifacts.

    Not persisted as an artifact: it holds no information that the features do
    not already hold.  Detection methods consume series and cite the
    individual features as inputs.
    """

    target_id: str
    name: str
    channel: str
    features: list[Feature]

    @property
    def times(self) -> list[float]:
        return [f.window_start for f in self.features]

    @property
    def values(self) -> list[float | None]:
        return [f.value for f in self.features]

    def defined(self) -> list[Feature]:
        return [f for f in self.features if f.value is not None]


class BaselineKind(str, Enum):
    HISTORICAL = "HISTORICAL"
    ROLLING = "ROLLING"
    CONTEXTUAL = "CONTEXTUAL"


class DistributionSummary(Frozen):
    """Robust and non-robust summaries kept side by side.

    Both are recorded because their disagreement is itself the contamination
    signal: a mean far from the median means the fitting window contained the
    kind of behavior the baseline is supposed to treat as exceptional.
    """

    n: int
    mean: float | None = None
    std: float | None = None
    median: float | None = None
    mad: float | None = None
    q05: float | None = None
    q25: float | None = None
    q75: float | None = None
    q95: float | None = None
    minimum: float | None = None
    maximum: float | None = None


class ContaminationReport(Frozen):
    """How much of the fitting window looked abnormal to the baseline itself."""

    method: str
    trimmed_fraction: float
    suspect_fraction: float
    robust_vs_classical_shift: float
    suspected_contaminated: bool
    notes: list[str] = Field(default_factory=list)


class Baseline(Artifact):
    """Expected behavior for one feature, with its fitting window declared.

    A baseline is a derived measurement (O0D), not a pattern: it says what was
    typical, not that anything is happening.
    """

    KIND: ClassVar[str] = "Baseline"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O0D
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "base"

    target_id: str
    feature_name: str
    channel: str
    baseline_kind: BaselineKind
    context_key: str | None = None
    fit_window_start: float
    fit_window_end: float
    n_features_used: int
    distribution: DistributionSummary
    #: expected value and the band outside which a sample is "not expected"
    expected: float | None
    tolerance_low: float | None
    tolerance_high: float | None
    tolerance_rule: str
    contamination: ContaminationReport
    version: str = "1.0.0"


# --------------------------------------------------------------------------
# O1 — patterns
# --------------------------------------------------------------------------


class PatternType(str, Enum):
    ANOMALY = "ANOMALY"
    PERIODICITY = "PERIODICITY"
    RECURRENCE_MOTIF = "RECURRENCE_MOTIF"
    BURST = "BURST"
    COVARIATION = "COVARIATION"
    SYNCHRONY = "SYNCHRONY"
    DRIFT = "DRIFT"


class DetectionRecord(Frozen):
    """Everything needed to reproduce and to criticise a detection.

    PBI-ARCH-001 §14 forbids returning a bare score; ``limitations`` is
    mandatory and non-empty, which forces each detector's author to state at
    least one way the detector can be wrong.
    """

    method: str
    method_version: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    statistic: float | None = None
    statistic_name: str = ""
    threshold: float | None = None
    limitations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "DetectionRecord":
        if any(not lim.strip() for lim in self.limitations):
            raise SchemaViolation("empty limitation string in DetectionRecord")
        return self


class Pattern(Artifact):
    """Structure claimed within one or two measurement series."""

    KIND: ClassVar[str] = "Pattern"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O1
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "pat"

    target_id: str
    pattern_type: PatternType
    channel: str
    feature_name: str
    window_start: float
    window_end: float
    description: str
    detection: DetectionRecord
    #: pattern-type-specific measurements (period, magnitude, motif, r, ...)
    measurements: dict[str, float | str | None] = Field(default_factory=dict)


class ChangePoint(Artifact):
    """A time at which a measurement series changed regime.

    Kept separate from :class:`Pattern` because the downstream state engine
    consumes change points structurally (as segment boundaries) rather than as
    generic findings.
    """

    KIND: ClassVar[str] = "ChangePoint"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O1
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "cp"

    target_id: str
    channel: str
    feature_name: str
    time: float
    #: half-width of the interval within which the true change time may lie
    time_uncertainty_s: float
    before_level: float | None
    after_level: float | None
    magnitude: float
    direction: Literal["INCREASE", "DECREASE", "SHAPE_CHANGE"]
    detection: DetectionRecord


# --------------------------------------------------------------------------
# O2 — relationships and regimes
# --------------------------------------------------------------------------


class RelationshipType(str, Enum):
    CORRELATION = "CORRELATION"
    LAGGED_CORRELATION = "LAGGED_CORRELATION"
    SYNCHRONIZATION = "SYNCHRONIZATION"


class ConfoundingCheck(Frozen):
    """The result of asking whether a covariation survives control.

    ``partialled_r`` is the association remaining after linearly removing each
    candidate confounder.  A large drop is not proof of confounding, and no
    drop is not proof of its absence; both facts are recorded rather than
    resolved.
    """

    candidates_tested: list[str]
    partialled_r: dict[str, float] = Field(default_factory=dict)
    largest_attenuation: float = 0.0
    confounding_plausible: bool = False
    note: str = ""


class Relationship(Artifact):
    """The claim that a measured covariation reflects a relationship.

    Promoted from a COVARIATION :class:`Pattern`.  The promotion is the point
    at which a number becomes an assertion, so it is where the confounding
    check and the stability check live.
    """

    KIND: ClassVar[str] = "Relationship"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O2
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "rel"

    target_id: str
    relationship_type: RelationshipType
    left: str
    right: str
    coefficient: float
    lag_s: float = 0.0
    n_points: int = 0
    #: correlation recomputed on disjoint halves of the window
    stability: list[float] = Field(default_factory=list)
    confounding: ConfoundingCheck
    causal_claim: Literal["NONE"] = "NONE"
    identifiability: Identifiability | None = None


class BehavioralRegime(Artifact):
    """A similarity class over time segments, in feature space.

    A regime is *not* a state.  It says "these spans resemble each other" —
    an O2 relationship — and deliberately carries no name drawn from the
    world.  Labels are ordinal (``REGIME_1``) so that no analyst can read
    meaning into them that the data did not supply.
    """

    KIND: ClassVar[str] = "BehavioralRegime"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O2
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "reg"

    target_id: str
    label: str
    feature_names: list[str]
    centroid: dict[str, float]
    dispersion: dict[str, float]
    member_segments: list[tuple[float, float]]
    n_members: int


# --------------------------------------------------------------------------
# O3 — state inference
# --------------------------------------------------------------------------


class StateCandidate(Frozen):
    """One regime the estimator considered, and how well it fit."""

    regime_id: str
    label: str
    distance: float
    score: float


class BehavioralState(Artifact):
    """The inference that a span of time was in some latent regime.

    ``label`` may be ``UNKNOWN``: when the best and second-best candidates are
    not separated by the discrimination margin, the estimator is required to
    decline rather than pick.  A state label is never ground truth.
    """

    KIND: ClassVar[str] = "BehavioralState"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O3
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "st"

    target_id: str
    label: str
    span_start: float
    span_end: float
    candidates: list[StateCandidate]
    competing_interpretations: list[str] = Field(default_factory=list)
    identifiability: Identifiability
    is_ground_truth: Literal[False] = False


class StateTransition(Artifact):
    """A move from one inferred state to another, with its evidence."""

    KIND: ClassVar[str] = "StateTransition"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O3
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "tr"

    target_id: str
    from_state_id: str
    to_state_id: str
    from_label: str
    to_label: str
    time: float
    time_uncertainty_s: float
    changepoint_ids: list[str] = Field(default_factory=list)
    magnitude: float = 0.0


__all__ = [
    "Target",
    "Sensor",
    "Observation",
    "NormalizedObservation",
    "ObservationInvalidation",
    "InvalidationReason",
    "Feature",
    "FeatureFamily",
    "FeatureSeries",
    "Baseline",
    "BaselineKind",
    "DistributionSummary",
    "ContaminationReport",
    "Pattern",
    "PatternType",
    "DetectionRecord",
    "ChangePoint",
    "Relationship",
    "RelationshipType",
    "ConfoundingCheck",
    "BehavioralRegime",
    "BehavioralState",
    "StateCandidate",
    "StateTransition",
    "Observability",
    "Unknown",
    "Identifiability",
]
