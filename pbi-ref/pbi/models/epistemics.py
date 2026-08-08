"""The PBI epistemic ladder and the structural rules that police it.

PBI-ARCH-001 §9 defines seven rungs::

    O0  Observation
    O1  Pattern
    O2  Correlation / Relationship
    O3  State inference
    O4  Hypothesis
    O5  Attribution
    O6  Conclusion

DEVIATION D-02 (see docs/deviations.md): the supplied ladder has no rung for
*derived measurement*.  A Feature or a Baseline is not an observation (it did
not come off a sensor) and it is not a pattern (it asserts no structure).
Collapsing them into either rung destroys exactly the distinction §2 demands.
This implementation therefore inserts ``O0D`` between O0 and O1.

Two structural rules replace developer discipline:

``PROMOTE``
    An artifact sits exactly one rung above its highest-ranked input.  This is
    the only way to move up the ladder, and it is always explicit.

``LATERAL``
    An artifact sits at the same rung as its highest-ranked input.  Used for
    aggregation (a fingerprint, an assessment, an evidence link).  A lateral
    artifact makes no claim beyond what its inputs already claim.

Any other relationship between an artifact's level and its inputs' levels
raises :class:`~pbi.errors.EpistemicViolation`.  In particular a rung can
never be skipped, so a Hypothesis (O4) cannot be built out of Observations
(O0) no matter how confident the code that builds it is.

Confidence is *not* part of this module.  Confidence and epistemic level are
independent axes: a 0.99-confidence Pattern is still a Pattern.
"""

from __future__ import annotations

from enum import Enum

from ..errors import EpistemicViolation


class EpistemicLevel(str, Enum):
    """A rung of the PBI epistemic ladder."""

    O0 = "O0"      # observation: recorded by a sensor
    O0D = "O0D"    # derived measurement: computed from observations, asserts nothing
    O1 = "O1"      # pattern: structure claimed within measurements
    O2 = "O2"      # relationship: structure claimed between measurement series
    O3 = "O3"      # state inference: latent regime attributed to a time span
    O4 = "O4"      # hypothesis: candidate explanation
    O5 = "O5"      # attribution: explanation bound to an actor or cause
    O6 = "O6"      # conclusion: adopted position

    @property
    def rank(self) -> int:
        return _RANKS[self]

    def __lt__(self, other: object) -> bool:  # type: ignore[override]
        if isinstance(other, EpistemicLevel):
            return self.rank < other.rank
        return NotImplemented

    def __le__(self, other: object) -> bool:  # type: ignore[override]
        if isinstance(other, EpistemicLevel):
            return self.rank <= other.rank
        return NotImplemented


_RANKS: dict[EpistemicLevel, int] = {
    EpistemicLevel.O0: 0,
    EpistemicLevel.O0D: 1,
    EpistemicLevel.O1: 2,
    EpistemicLevel.O2: 3,
    EpistemicLevel.O3: 4,
    EpistemicLevel.O4: 5,
    EpistemicLevel.O5: 6,
    EpistemicLevel.O6: 7,
}

LEVEL_DESCRIPTIONS: dict[EpistemicLevel, str] = {
    EpistemicLevel.O0: "observation — what a sensor recorded",
    EpistemicLevel.O0D: "derived measurement — arithmetic over observations",
    EpistemicLevel.O1: "pattern — structure claimed within a measurement series",
    EpistemicLevel.O2: "relationship — structure claimed between series",
    EpistemicLevel.O3: "state inference — a latent regime attributed to a span",
    EpistemicLevel.O4: "hypothesis — a candidate explanation",
    EpistemicLevel.O5: "attribution — an explanation bound to an actor or cause",
    EpistemicLevel.O6: "conclusion — a position the analyst has adopted",
}


class DerivationMode(str, Enum):
    """How an artifact's level relates to the levels of its inputs."""

    ROOT = "ROOT"          # no inputs; only legal at O0
    PROMOTE = "PROMOTE"    # exactly one rung above the highest input
    LATERAL = "LATERAL"    # same rung as the highest input


def check_derivation(
    kind: str,
    level: EpistemicLevel,
    input_levels: list[EpistemicLevel],
    mode: DerivationMode,
) -> None:
    """Validate one derivation step, or raise :class:`EpistemicViolation`."""
    if mode is DerivationMode.ROOT:
        if input_levels:
            raise EpistemicViolation(
                f"{kind}: ROOT derivation cannot have inputs (got {len(input_levels)})"
            )
        if level is not EpistemicLevel.O0:
            raise EpistemicViolation(
                f"{kind}: only O0 artifacts may be ROOT; got {level.value}. "
                "Every derived artifact must record the inputs it came from."
            )
        return

    if not input_levels:
        raise EpistemicViolation(
            f"{kind}: {mode.value} derivation at {level.value} has no inputs. "
            "An artifact above O0 without inputs is unfalsifiable by construction."
        )

    highest = max(input_levels, key=lambda lvl: lvl.rank)

    if highest.rank > level.rank:
        raise EpistemicViolation(
            f"{kind} at {level.value} consumes a {highest.value} input. "
            "An artifact may not sit below its own evidence."
        )

    if mode is DerivationMode.LATERAL:
        if highest.rank != level.rank:
            raise EpistemicViolation(
                f"{kind}: LATERAL derivation requires the highest input to be at "
                f"{level.value}, but the highest input is {highest.value}. "
                "Lateral aggregation may not raise a claim."
            )
        return

    # PROMOTE
    if level.rank - highest.rank != 1:
        raise EpistemicViolation(
            f"{kind}: illegal promotion {highest.value} -> {level.value}. "
            f"Promotion moves exactly one rung; this skips "
            f"{level.rank - highest.rank - 1} rung(s). "
            "Build the intermediate artifact explicitly instead."
        )


def explain_level(level: EpistemicLevel) -> str:
    return f"{level.value}: {LEVEL_DESCRIPTIONS[level]}"
