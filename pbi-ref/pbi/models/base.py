"""Artifact base class, provenance, uncertainty and the "unknown" vocabulary.

Everything the pipeline produces is an :class:`Artifact`: frozen, content
addressed, and carrying the record of how it came to exist.  The base class
does four jobs that would otherwise be left to developer discipline:

1. it refuses construction of an artifact whose epistemic level is illegal
   with respect to its inputs (:mod:`pbi.models.epistemics`);
2. it refuses construction of a derived artifact with no declared inputs;
3. it computes a deterministic, content-addressed id;
4. it makes the object immutable.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..errors import ProvenanceViolation, SchemaViolation
from ..ids import make_id, strip_volatile
from .epistemics import DerivationMode, EpistemicLevel, check_derivation

# --------------------------------------------------------------------------
# supporting value objects
# --------------------------------------------------------------------------


class Frozen(BaseModel):
    """Immutable, strictly-validated value object (not an artifact)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class InputRef(Frozen):
    """A typed reference to an artifact that was consumed as input."""

    id: str
    kind: str
    level: EpistemicLevel
    role: str = "input"


class Assumption(Frozen):
    """An assumption that was active while an artifact was produced."""

    name: str
    statement: str
    #: what would have to be true in the data for the assumption to fail
    violated_if: str | None = None


class Provenance(Frozen):
    """Why an artifact exists, and what would be needed to rebuild it.

    ``method`` / ``method_version`` / ``parameters`` together identify the
    computation.  ``inputs`` identifies its arguments.  ``assumptions``
    records what the method took for granted.  A reader holding the input
    artifacts, the method version and the parameters can re-execute the step
    and must obtain an artifact with an identical id.
    """

    method: str
    method_version: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: list[InputRef] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    code_version: str = "pbi-ref/0.1.0"
    #: volatile: excluded from content identity
    run_id: str | None = None
    created_at: float = Field(default_factory=time.time)

    @property
    def input_ids(self) -> list[str]:
        return [ref.id for ref in self.inputs]

    @property
    def input_levels(self) -> list[EpistemicLevel]:
        return [ref.level for ref in self.inputs]


class Uncertainty(Frozen):
    """Confidence, plus the reason the number is what it is.

    ``basis`` is mandatory.  PBI-ARCH-001 §14 forbids unexplained scores, so a
    confidence with no stated derivation cannot be represented in this schema.
    ``calibrated`` defaults to ``False``: nothing in the MVP produces a
    calibrated probability, and claiming otherwise would be a lie the blind
    evaluation would catch anyway.
    """

    confidence: float = Field(ge=0.0, le=1.0)
    basis: str = Field(min_length=1)
    interval: tuple[float, float] | None = None
    calibrated: bool = False
    caveats: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_interval(self) -> "Uncertainty":
        if self.interval is not None:
            lo, hi = self.interval
            if lo > hi:
                raise SchemaViolation(f"uncertainty interval reversed: {self.interval}")
        return self


class UnknownCode(str, Enum):
    """The vocabulary of non-answers (PBI-ARCH-001 §10)."""

    UNKNOWN = "UNKNOWN"
    UNRESOLVED = "UNRESOLVED"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    AMBIGUOUS = "AMBIGUOUS"
    CONFOUNDED = "CONFOUNDED"


class Unknown(Frozen):
    """A first-class negative result.

    ``resolved_by`` is the operational half: an Unknown that cannot say what
    would resolve it is a shrug, not an analytical output.
    """

    code: UnknownCode
    statement: str
    blocking_factors: list[str] = Field(default_factory=list)
    resolved_by: list[str] = Field(default_factory=list)
    scope: str | None = None


class IdentifiabilityStatus(str, Enum):
    IDENTIFIABLE = "IDENTIFIABLE"
    PARTIALLY_IDENTIFIABLE = "PARTIALLY_IDENTIFIABLE"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"
    CONFOUNDED = "CONFOUNDED"


class Identifiability(Frozen):
    """Whether the available observations can discriminate the candidates.

    ``discriminating_power`` is the normalised separation between the best and
    the second-best candidate.  Near zero means the data does not choose, no
    matter how good either candidate looks in isolation.
    """

    status: IdentifiabilityStatus
    discriminating_power: float = Field(ge=0.0, le=1.0)
    candidates_considered: list[str] = Field(default_factory=list)
    confounders_present: list[str] = Field(default_factory=list)
    reason: str = ""


class ObservationGap(Frozen):
    start: float
    end: float
    reason: str = "no observations recorded"


class Observability(Frozen):
    """What the sensors could and could not have seen.

    Every downstream claim is conditional on this object.  A high-confidence
    inference over 4% observational coverage is a statement about the 4%.
    """

    window_start: float
    window_end: float
    sensors: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    coverage_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    nominal_sampling_interval_s: float | None = None
    observed_sampling_interval_s: float | None = None
    gaps: list[ObservationGap] = Field(default_factory=list)
    blind_spots: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# artifact base
# --------------------------------------------------------------------------


class Artifact(Frozen):
    """Base class for every persisted PBI object.

    Subclasses declare three class variables:

    ``KIND``   stable type name, part of the content digest
    ``LEVEL``  fixed epistemic level, or ``None`` for lateral aggregates whose
               level is the maximum level of their inputs
    ``MODE``   ROOT / PROMOTE / LATERAL
    """

    KIND: ClassVar[str] = "Artifact"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "art"

    id: str = ""
    kind: str = ""
    epistemic_level: EpistemicLevel | None = None
    derivation_mode: DerivationMode | None = None
    provenance: Provenance
    uncertainty: Uncertainty | None = None
    unknown: Unknown | None = None
    #: id of the artifact this one replaces (lineage is never overwritten)
    supersedes: str | None = None
    created_at: float = Field(default_factory=time.time)

    @model_validator(mode="after")
    def _finalize(self) -> "Artifact":
        cls = type(self)
        input_levels = self.provenance.input_levels

        level = cls.LEVEL
        if level is None:
            if not input_levels:
                raise ProvenanceViolation(
                    f"{cls.KIND}: lateral aggregate declared no inputs, so its "
                    "epistemic level is undefined."
                )
            level = max(input_levels, key=lambda lvl: lvl.rank)

        check_derivation(cls.KIND, level, input_levels, cls.MODE)

        if level.rank >= EpistemicLevel.O1.rank and self.uncertainty is None:
            raise SchemaViolation(
                f"{cls.KIND} at {level.value} must carry an Uncertainty. "
                "Claims above O0D are not permitted to be silent about confidence."
            )

        object.__setattr__(self, "kind", cls.KIND)
        object.__setattr__(self, "epistemic_level", level)
        object.__setattr__(self, "derivation_mode", cls.MODE)

        payload = strip_volatile(self.model_dump(mode="json"))
        object.__setattr__(self, "id", make_id(cls.ID_PREFIX, payload))
        return self

    # -- convenience -------------------------------------------------------

    def ref(self, role: str = "input") -> InputRef:
        """Return an :class:`InputRef` pointing at this artifact."""
        assert self.epistemic_level is not None  # set by _finalize
        return InputRef(id=self.id, kind=self.kind, level=self.epistemic_level, role=role)

    @property
    def level(self) -> EpistemicLevel:
        assert self.epistemic_level is not None
        return self.epistemic_level

    def summary(self) -> str:
        return f"[{self.level.value}] {self.kind} {self.id}"


class Supersession(Artifact):
    """An append-only record that one artifact replaces another.

    Neither artifact is modified.  ``supersedes`` on the replacement and this
    record together make the revision history reconstructable in both
    directions without ever rewriting the past.
    """

    KIND: ClassVar[str] = "Supersession"
    LEVEL: ClassVar[EpistemicLevel | None] = None
    MODE: ClassVar[DerivationMode] = DerivationMode.LATERAL
    ID_PREFIX: ClassVar[str] = "sup"

    superseded_id: str
    replacement_id: str
    reason: str
    kind_of_change: Literal["CORRECTION", "REFINEMENT", "INVALIDATION", "RECOMPUTE"]
