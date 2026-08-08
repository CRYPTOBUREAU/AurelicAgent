"""Hypotheses, evidence, falsification, and the two rungs the MVP declines to
climb (attribution and conclusion).

Three design choices are load-bearing:

*Evidence points at hypotheses, not the reverse.*  A hypothesis is created
from the artifacts that motivated it; evidence links are separate, additive
records.  Contradictory evidence discovered an hour later therefore needs no
mutation of the hypothesis — which is what makes ``SUPPORTED -> WEAKENED``
expressible at all.

*Status is a fold, not a field.*  A hypothesis carries only its initial
status.  Every subsequent status change is an immutable
:class:`HypothesisRevision`, so the history of belief is reconstructable and a
"confidence increases forever" model is not representable.

*Falsification conditions are machine-evaluable predicates*, not prose.  Prose
falsification conditions are decoration; a predicate can actually be run
against the artifact store and can actually fail.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import Field

from .base import Artifact, Frozen, Identifiability, Unknown
from .epistemics import DerivationMode, EpistemicLevel


class HypothesisStatus(str, Enum):
    PROPOSED = "PROPOSED"
    ACTIVE = "ACTIVE"
    SUPPORTED = "SUPPORTED"
    WEAKENED = "WEAKENED"
    REJECTED = "REJECTED"
    UNRESOLVED = "UNRESOLVED"
    REOPENED = "REOPENED"


class EvidencePolarity(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    NEUTRAL = "NEUTRAL"
    #: separates two named hypotheses regardless of which way it points
    DISCRIMINATING = "DISCRIMINATING"


class PredicateKind(str, Enum):
    """The predicate vocabulary a falsification condition may use.

    Deliberately small.  Every predicate here can be evaluated against the
    artifact store without human interpretation, which is the property that
    makes falsification real rather than rhetorical.
    """

    CHANGEPOINT_ABSENT_IN_WINDOW = "CHANGEPOINT_ABSENT_IN_WINDOW"
    PERIODICITY_PERSISTS_ACROSS = "PERIODICITY_PERSISTS_ACROSS"
    FEATURE_SHIFT_BELOW = "FEATURE_SHIFT_BELOW"
    STATE_LABELS_EQUAL = "STATE_LABELS_EQUAL"
    ANOMALY_RATE_ABOVE = "ANOMALY_RATE_ABOVE"
    OBSERVATION_COUNT_BELOW = "OBSERVATION_COUNT_BELOW"
    RELATIONSHIP_SURVIVES_CONTROL = "RELATIONSHIP_SURVIVES_CONTROL"


class FalsificationCondition(Frozen):
    """A statement whose truth would count against the hypothesis.

    ``predicate`` is evaluated by :mod:`pbi.hypothesis.falsification`.  If it
    evaluates true, the hypothesis is weakened or rejected — never quietly
    reinterpreted.
    """

    condition_id: str
    statement: str
    predicate: PredicateKind
    parameters: dict[str, Any] = Field(default_factory=dict)
    #: when true, the condition holds if the predicate evaluates FALSE
    negate: bool = False
    #: what it means for the hypothesis if the condition holds
    effect_if_true: Literal["REJECT", "WEAKEN"] = "WEAKEN"


class DiscriminatingObservation(Frozen):
    """An observation that has not been made but would separate hypotheses.

    This is the honest output of an under-determined analysis: not a verdict,
    but a statement of what would produce one.
    """

    statement: str
    would_support: list[str] = Field(default_factory=list)
    would_contradict: list[str] = Field(default_factory=list)
    obtainable_passively: bool = True


class Hypothesis(Artifact):
    """A candidate explanation for state-level behavior.

    Anchored at O3 by construction: the epistemic rules refuse a hypothesis
    that is not grounded in at least one state inference.  In practice this
    means "you may not explain behavior you have not first committed to
    having read".
    """

    KIND: ClassVar[str] = "Hypothesis"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O4
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "hyp"

    target_id: str
    label: str
    statement: str
    generator: str
    #: hypothesis family, used to pair competitors (e.g. REGIME_CHANGE)
    family: str
    scope_start: float
    scope_end: float
    falsification_conditions: list[FalsificationCondition] = Field(min_length=1)
    discriminating_observations: list[DiscriminatingObservation] = Field(default_factory=list)
    #: labels of hypotheses this one competes with; resolved to ids in the set
    competes_with: list[str] = Field(default_factory=list)
    initial_status: HypothesisStatus = HypothesisStatus.PROPOSED
    #: prior stated before evidence accounting; kept separate from posterior
    prior_note: str = "no numeric prior asserted"


class Evidence(Artifact):
    """A link between an analytical artifact and a hypothesis.

    ``root_observation_ids`` is the set of O0 observations the source artifact
    ultimately rests on.  Two pieces of evidence over the same root
    observations are not two pieces of evidence, and the adjudicator uses this
    field to refuse to count them twice.
    """

    KIND: ClassVar[str] = "Evidence"
    LEVEL: ClassVar[EpistemicLevel | None] = None  # lateral: level of the hypothesis
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "ev"

    hypothesis_id: str
    source_artifact_id: str
    source_kind: str
    source_level: EpistemicLevel
    polarity: EvidencePolarity
    weight: float = Field(ge=0.0, le=1.0)
    rationale: str
    root_observation_ids: list[str] = Field(default_factory=list)
    basis_size: int = 0


class FalsificationEvaluation(Artifact):
    """The result of running one falsification predicate against the store."""

    KIND: ClassVar[str] = "FalsificationEvaluation"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "fev"

    hypothesis_id: str
    condition_id: str
    predicate: PredicateKind
    outcome: Literal["TRUE", "FALSE", "NOT_EVALUABLE"]
    detail: str
    effect_applied: Literal["REJECT", "WEAKEN", "NONE"]


class HypothesisRevision(Artifact):
    """An immutable status change.

    Folding the revisions in order yields the current status; nothing is
    overwritten, so a hypothesis that was SUPPORTED and is now REJECTED still
    shows both.
    """

    KIND: ClassVar[str] = "HypothesisRevision"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "hrev"

    hypothesis_id: str
    sequence: int
    from_status: HypothesisStatus
    to_status: HypothesisStatus
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)


class Adjudication(Frozen):
    """The outcome of comparing competing hypotheses over shared evidence."""

    leading_hypothesis_id: str | None
    runner_up_id: str | None
    leading_support: float
    runner_up_support: float
    margin: float
    required_margin: float
    decided: bool
    #: independent observation basis behind each hypothesis, after dedup
    independent_basis: dict[str, int] = Field(default_factory=dict)
    note: str = ""


class HypothesisSet(Artifact):
    """A family of mutually competing hypotheses and their adjudication.

    When the margin between the top two is below the required margin the set
    carries an :class:`~pbi.models.base.Unknown` with code ``AMBIGUOUS`` or
    ``UNRESOLVED`` and no leader is named.  That is a successful outcome, not
    a failure to produce one.
    """

    KIND: ClassVar[str] = "HypothesisSet"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "hset"

    target_id: str
    family: str
    scope_start: float
    scope_end: float
    hypothesis_ids: list[str]
    adjudication: Adjudication
    identifiability: Identifiability


# --------------------------------------------------------------------------
# rungs the MVP defines but does not climb
# --------------------------------------------------------------------------


class Attribution(Artifact):
    """O5 — binding an explanation to an actor or a cause.

    Schema present, generator NOT IMPLEMENTED (PBI-ARCH-001 §27 excludes
    autonomous attribution).  It exists here so that the ladder is complete
    and so that the illegal-promotion tests have a real O5 type to refuse.
    """

    KIND: ClassVar[str] = "Attribution"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O5
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "attr"

    target_id: str
    hypothesis_id: str
    attributed_to: str
    statement: str
    alternative_attributions: list[str] = Field(default_factory=list)
    identifiability: Identifiability


class Conclusion(Artifact):
    """O6 — a position adopted by an analyst.

    Schema present, generator NOT IMPLEMENTED.  Reaching O6 requires an O5
    input, so no automated path in this implementation can produce one.  That
    is intentional: the MVP reports, it does not conclude.
    """

    KIND: ClassVar[str] = "Conclusion"
    LEVEL: ClassVar[EpistemicLevel | None] = EpistemicLevel.O6
    MODE: ClassVar[DerivationMode] = DerivationMode.PROMOTE
    ID_PREFIX: ClassVar[str] = "concl"

    target_id: str
    statement: str
    adopted_by: str
    residual_unknowns: list[Unknown] = Field(default_factory=list)
