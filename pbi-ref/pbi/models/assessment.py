"""The PBI assessment: the machine- and human-readable analytical output.

DEVIATION D-04 (docs/deviations.md).  PBI-ARCH-001 §19 lists a CONCLUSION-like
role for the assessment, but §9 places conclusions at O6 — two rungs above the
hypotheses the MVP can actually produce.  Rather than skip those rungs, a
:class:`PBIAssessment` is a **lateral aggregate**: its epistemic level is the
level of the highest artifact it contains, and ``is_conclusion`` is a
``Literal[False]``.  An assessment reports the state of an analysis.  It does
not adopt a position, and this implementation provides no code path that lets
it.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from .base import Artifact, Frozen, Identifiability, Observability, Unknown
from .epistemics import DerivationMode, EpistemicLevel


class ObservedSection(Frozen):
    """What was recorded — no interpretation permitted in this section."""

    target_id: str
    window_start: float
    window_end: float
    n_observations: int
    n_invalidated: int
    channels: list[str] = Field(default_factory=list)
    sensors: list[str] = Field(default_factory=list)
    observability: Observability


class DetectedItem(Frozen):
    artifact_id: str
    kind: str
    level: EpistemicLevel
    summary: str
    method: str
    method_version: str
    confidence: float
    confidence_basis: str
    limitations: list[str] = Field(default_factory=list)


class InferredItem(Frozen):
    artifact_id: str
    kind: str
    level: EpistemicLevel
    summary: str
    confidence: float
    confidence_basis: str
    competing_interpretations: list[str] = Field(default_factory=list)


class HypothesisSummary(Frozen):
    hypothesis_id: str
    label: str
    statement: str
    status: str
    support: float
    contradiction: float
    independent_basis: int
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    contradictory_evidence_ids: list[str] = Field(default_factory=list)
    falsification_conditions: list[str] = Field(default_factory=list)
    falsification_results: list[str] = Field(default_factory=list)


class CompetingSetSummary(Frozen):
    set_id: str
    family: str
    hypothesis_ids: list[str]
    decided: bool
    leading_hypothesis_id: str | None
    margin: float
    required_margin: float
    note: str
    unknown: Unknown | None = None


class ConfidenceSection(Frozen):
    """Confidence, reported per epistemic level and never aggregated across.

    A single number spanning O1 and O4 would imply the levels are commensurable
    and invite exactly the collapse §2 forbids.
    """

    by_level: dict[str, float] = Field(default_factory=dict)
    calibrated: bool = False
    basis: str = ""
    caveats: list[str] = Field(default_factory=list)


class ProvenanceSection(Frozen):
    run_id: str
    code_version: str
    method_versions: dict[str, str] = Field(default_factory=dict)
    parameter_digest: str = ""
    input_digest: str = ""
    n_artifacts: int = 0
    reproducible: bool = True
    note: str = ""


class PBIAssessment(Artifact):
    """The full analytical output for one target over one window."""

    KIND: ClassVar[str] = "PBIAssessment"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "assess"

    target_id: str
    assessment_version: str = "1.0.0"

    observed: ObservedSection
    detected: list[DetectedItem] = Field(default_factory=list)
    inferred: list[InferredItem] = Field(default_factory=list)
    hypotheses: list[HypothesisSummary] = Field(default_factory=list)
    competing_hypotheses: list[CompetingSetSummary] = Field(default_factory=list)
    identifiability: Identifiability
    unknowns: list[Unknown] = Field(default_factory=list)
    falsification: list[str] = Field(default_factory=list)
    confidence: ConfidenceSection
    provenance_section: ProvenanceSection

    fingerprint_id: str | None = None
    is_conclusion: Literal[False] = False
