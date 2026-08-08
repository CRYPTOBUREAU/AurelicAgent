"""Epistemic tests: illegal promotion must be impossible, not merely discouraged."""

from __future__ import annotations

import pytest

from pbi.errors import EpistemicViolation, SchemaViolation
from pbi.models import (
    Assumption,
    Attribution,
    Conclusion,
    DerivationMode,
    DetectionRecord,
    EpistemicLevel,
    Feature,
    FeatureFamily,
    Hypothesis,
    Identifiability,
    IdentifiabilityStatus,
    InputRef,
    Observation,
    Pattern,
    PatternType,
    Provenance,
    Uncertainty,
    check_derivation,
)
from pbi.models.hypothesis import FalsificationCondition, PredicateKind


def _prov(inputs: list[InputRef], method: str = "test") -> Provenance:
    return Provenance(method=method, method_version="0.0.1", inputs=inputs)


def _ref(level: EpistemicLevel, kind: str = "Thing", ident: str = "x:1") -> InputRef:
    return InputRef(id=ident, kind=kind, level=level)


def _uncertainty() -> Uncertainty:
    return Uncertainty(confidence=0.99, basis="fixed for test")


# -- ladder ordering --------------------------------------------------------


def test_levels_are_ordered():
    ladder = [
        EpistemicLevel.O0,
        EpistemicLevel.O0D,
        EpistemicLevel.O1,
        EpistemicLevel.O2,
        EpistemicLevel.O3,
        EpistemicLevel.O4,
        EpistemicLevel.O5,
        EpistemicLevel.O6,
    ]
    assert [lvl.rank for lvl in ladder] == sorted(lvl.rank for lvl in ladder)
    assert EpistemicLevel.O1 < EpistemicLevel.O4


# -- the rules themselves ---------------------------------------------------


def test_promotion_of_exactly_one_rung_is_legal():
    check_derivation("X", EpistemicLevel.O1, [EpistemicLevel.O0D], DerivationMode.PROMOTE)


def test_promotion_skipping_a_rung_is_rejected():
    with pytest.raises(EpistemicViolation, match="illegal promotion"):
        check_derivation("X", EpistemicLevel.O4, [EpistemicLevel.O1], DerivationMode.PROMOTE)


def test_artifact_may_not_sit_below_its_evidence():
    with pytest.raises(EpistemicViolation, match="may not sit below its own evidence"):
        check_derivation("X", EpistemicLevel.O1, [EpistemicLevel.O3], DerivationMode.PROMOTE)


def test_lateral_may_not_raise_a_claim():
    with pytest.raises(EpistemicViolation, match="may not raise a claim"):
        check_derivation("X", EpistemicLevel.O3, [EpistemicLevel.O1], DerivationMode.LATERAL)


def test_derived_artifact_without_inputs_is_rejected():
    with pytest.raises(EpistemicViolation, match="has no inputs"):
        check_derivation("X", EpistemicLevel.O1, [], DerivationMode.PROMOTE)


def test_root_is_only_legal_at_o0():
    with pytest.raises(EpistemicViolation, match="only O0 artifacts may be ROOT"):
        check_derivation("X", EpistemicLevel.O1, [], DerivationMode.ROOT)


# -- the rules as enforced by real model classes ----------------------------


def test_hypothesis_cannot_be_built_from_observations():
    """The headline case: O0 -> O4 in one step is not expressible."""
    with pytest.raises(EpistemicViolation, match="illegal promotion"):
        Hypothesis(
            provenance=_prov([_ref(EpistemicLevel.O0, "Observation", "obs:1")]),
            uncertainty=_uncertainty(),
            target_id="t",
            label="H_BAD",
            statement="the target is doing something",
            generator="test",
            family="F",
            scope_start=0.0,
            scope_end=1.0,
            falsification_conditions=[
                FalsificationCondition(
                    condition_id="F1",
                    statement="never",
                    predicate=PredicateKind.STATE_LABELS_EQUAL,
                )
            ],
        )


def test_hypothesis_from_a_state_is_legal():
    hypothesis = Hypothesis(
        provenance=_prov([_ref(EpistemicLevel.O3, "BehavioralState", "st:1")]),
        uncertainty=_uncertainty(),
        target_id="t",
        label="H_OK",
        statement="a transition occurred",
        generator="test",
        family="F",
        scope_start=0.0,
        scope_end=1.0,
        falsification_conditions=[
            FalsificationCondition(
                condition_id="F1",
                statement="s",
                predicate=PredicateKind.STATE_LABELS_EQUAL,
            )
        ],
    )
    assert hypothesis.level is EpistemicLevel.O4


def test_pattern_cannot_be_built_from_a_state():
    with pytest.raises(EpistemicViolation):
        Pattern(
            provenance=_prov([_ref(EpistemicLevel.O3, "BehavioralState", "st:1")]),
            uncertainty=_uncertainty(),
            target_id="t",
            pattern_type=PatternType.ANOMALY,
            channel="c",
            feature_name="f",
            window_start=0.0,
            window_end=1.0,
            description="d",
            detection=DetectionRecord(
                method="m", method_version="1", limitations=["only a test"]
            ),
        )


def test_conclusion_requires_an_attribution():
    """No automated path can reach O6, because the MVP produces no O5."""
    with pytest.raises(EpistemicViolation, match="illegal promotion"):
        Conclusion(
            provenance=_prov([_ref(EpistemicLevel.O4, "Hypothesis", "hyp:1")]),
            uncertainty=_uncertainty(),
            target_id="t",
            statement="the target was doing X",
            adopted_by="analyst",
        )


def test_attribution_from_a_hypothesis_is_legal_but_unused():
    attribution = Attribution(
        provenance=_prov([_ref(EpistemicLevel.O4, "Hypothesis", "hyp:1")]),
        uncertainty=_uncertainty(),
        target_id="t",
        hypothesis_id="hyp:1",
        attributed_to="some actor",
        statement="attributed",
        identifiability=Identifiability(
            status=IdentifiabilityStatus.NON_IDENTIFIABLE,
            discriminating_power=0.0,
            reason="test",
        ),
    )
    assert attribution.level is EpistemicLevel.O5


# -- confidence and level are independent -----------------------------------


def test_confidence_does_not_change_epistemic_level():
    """A 0.999-confidence pattern is still O1.  Certainty is not promotion."""
    levels = set()
    for confidence in (0.0, 0.5, 0.999, 1.0):
        pattern = Pattern(
            provenance=_prov([_ref(EpistemicLevel.O0D, "Feature", "feat:1")]),
            uncertainty=Uncertainty(confidence=confidence, basis="test sweep"),
            target_id="t",
            pattern_type=PatternType.ANOMALY,
            channel="c",
            feature_name="f",
            window_start=0.0,
            window_end=1.0,
            description="d",
            detection=DetectionRecord(
                method="m", method_version="1", limitations=["only a test"]
            ),
        )
        levels.add(pattern.level)
    assert levels == {EpistemicLevel.O1}


def test_claims_above_o0d_must_state_a_confidence():
    with pytest.raises(SchemaViolation, match="must carry an Uncertainty"):
        Pattern(
            provenance=_prov([_ref(EpistemicLevel.O0D, "Feature", "feat:1")]),
            target_id="t",
            pattern_type=PatternType.ANOMALY,
            channel="c",
            feature_name="f",
            window_start=0.0,
            window_end=1.0,
            description="d",
            detection=DetectionRecord(
                method="m", method_version="1", limitations=["only a test"]
            ),
        )


def test_confidence_requires_a_basis():
    with pytest.raises(Exception):
        Uncertainty(confidence=0.9, basis="")


def test_detection_record_requires_a_limitation():
    with pytest.raises(Exception):
        DetectionRecord(method="m", method_version="1", limitations=[])


# -- level assignment of the real pipeline artifacts ------------------------


def test_feature_is_a_derived_measurement_not_an_observation():
    feature = Feature(
        provenance=_prov([_ref(EpistemicLevel.O0, "Observation", "obs:1")]),
        target_id="t",
        name="event_rate",
        family=FeatureFamily.TEMPORAL,
        channel="c",
        window_start=0.0,
        window_end=10.0,
        value=1.0,
    )
    assert feature.level is EpistemicLevel.O0D
    assert feature.level is not EpistemicLevel.O0
    assert feature.level is not EpistemicLevel.O1


def test_observation_is_root_and_may_not_declare_inputs():
    with pytest.raises(EpistemicViolation, match="ROOT derivation cannot have inputs"):
        Observation(
            provenance=_prov([_ref(EpistemicLevel.O0, "Observation", "obs:0")]),
            target_id="t",
            sensor_id="s",
            timestamp=1.0,
            channel="c",
            value=1.0,
        )
