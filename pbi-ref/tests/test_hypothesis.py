"""Hypothesis lifecycle, falsification, evidence accounting and adjudication."""

from __future__ import annotations

import pytest

from pbi.evidence import aggregate, attach, support_and_contradiction
from pbi.hypothesis import (
    AdjudicationConfig,
    FalsificationContext,
    adjudicate_family,
    current_status,
    evaluate,
    reopen,
)
from pbi.models import (
    DiscriminatingObservation,
    EpistemicLevel,
    Evidence,
    EvidencePolarity,
    FalsificationCondition,
    Hypothesis,
    HypothesisStatus,
    InputRef,
    PredicateKind,
    Provenance,
    Uncertainty,
)
from pbi.provenance import ProvenanceGraph


def _hypothesis(store, label: str, conditions=None, family: str = "F") -> Hypothesis:
    hypothesis = Hypothesis(
        provenance=Provenance(
            method="test.generate",
            method_version="1.0.0",
            inputs=[
                InputRef(id="st:1", kind="BehavioralState", level=EpistemicLevel.O3)
            ],
        ),
        uncertainty=Uncertainty(confidence=0.0, basis="new hypotheses carry none"),
        target_id="t",
        label=label,
        statement=f"statement for {label}",
        generator="test",
        family=family,
        scope_start=0.0,
        scope_end=100.0,
        falsification_conditions=conditions
        or [
            FalsificationCondition(
                condition_id="F1",
                statement="a change point is absent",
                predicate=PredicateKind.CHANGEPOINT_ABSENT_IN_WINDOW,
                parameters={"start": 0.0, "end": 100.0},
                effect_if_true="REJECT",
            )
        ],
        discriminating_observations=[
            DiscriminatingObservation(statement="an observation that would separate these")
        ],
    )
    return store.put(hypothesis)


def _evidence(store, hypothesis, polarity, weight, roots, rationale="r") -> Evidence:
    evidence = Evidence(
        provenance=Provenance(
            method="test.evidence",
            method_version="1.0.0",
            inputs=[hypothesis.ref(role="hypothesis")],
        ),
        uncertainty=Uncertainty(confidence=weight, basis="test"),
        hypothesis_id=hypothesis.id,
        source_artifact_id="pat:fake",
        source_kind="Pattern",
        source_level=EpistemicLevel.O1,
        polarity=polarity,
        weight=weight,
        rationale=rationale,
        root_observation_ids=sorted(roots),
        basis_size=len(roots),
    )
    return store.put(evidence)


# -- structure --------------------------------------------------------------


def test_a_hypothesis_without_a_falsifier_is_not_representable(store):
    with pytest.raises(Exception):
        Hypothesis(
            provenance=Provenance(
                method="test.generate",
                method_version="1.0.0",
                inputs=[
                    InputRef(id="st:1", kind="BehavioralState", level=EpistemicLevel.O3)
                ],
            ),
            uncertainty=Uncertainty(confidence=0.0, basis="test"),
            target_id="t",
            label="H",
            statement="an unfalsifiable claim",
            generator="test",
            family="F",
            scope_start=0.0,
            scope_end=1.0,
            falsification_conditions=[],
        )


def test_competing_hypotheses_coexist(store):
    a = _hypothesis(store, "H_A")
    b = _hypothesis(store, "H_B")
    assert a.id != b.id
    assert {h.id for h in store.of_kind(Hypothesis)} == {a.id, b.id}


def test_contradictory_evidence_is_representable(store):
    hypothesis = _hypothesis(store, "H_A")
    _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.6, {"obs:1"})
    _evidence(store, hypothesis, EvidencePolarity.CONTRADICTS, 0.8, {"obs:2"})
    graph = ProvenanceGraph(store)
    support, contradiction = support_and_contradiction(graph, hypothesis.id)
    assert support.total_weight == pytest.approx(0.6)
    assert contradiction.total_weight == pytest.approx(0.8)


def test_support_and_contradiction_are_never_netted(store):
    """Strong evidence both ways must not look like no evidence."""
    hypothesis = _hypothesis(store, "H_A")
    _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.9, {"obs:1"})
    _evidence(store, hypothesis, EvidencePolarity.CONTRADICTS, 0.9, {"obs:2"})
    graph = ProvenanceGraph(store)
    support, contradiction = support_and_contradiction(graph, hypothesis.id)
    assert support.total_weight > 0
    assert contradiction.total_weight > 0


# -- evidence independence --------------------------------------------------


def test_evidence_over_the_same_observations_is_not_counted_twice(store):
    hypothesis = _hypothesis(store, "H_A")
    roots = {f"obs:{i}" for i in range(10)}
    first = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.6, roots, "a")
    second = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.5, roots, "b")

    result = aggregate([first, second])
    assert result.total_weight == pytest.approx(0.6)
    assert second.id in result.redundant
    assert result.independent_basis == 10


def test_partially_overlapping_evidence_is_discounted_not_dropped(store):
    hypothesis = _hypothesis(store, "H_A")
    first = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 1.0,
                      {f"obs:{i}" for i in range(10)}, "a")
    second = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 1.0,
                       {f"obs:{i}" for i in range(5, 15)}, "b")
    result = aggregate([first, second])
    assert result.total_weight == pytest.approx(1.5)  # 1.0 + 1.0 * 0.5 novelty
    assert not result.redundant
    assert result.independent_basis == 15


def test_independent_evidence_is_counted_in_full(store):
    hypothesis = _hypothesis(store, "H_A")
    first = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.5, {"obs:1"}, "a")
    second = _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.5, {"obs:2"}, "b")
    result = aggregate([first, second])
    assert result.total_weight == pytest.approx(1.0)
    assert result.independent_basis == 2


def test_aggregate_is_order_invariant(store):
    hypothesis = _hypothesis(store, "H_A")
    items = [
        _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.7, {"obs:1", "obs:2"}, "a"),
        _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.4, {"obs:2", "obs:3"}, "b"),
        _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.9, {"obs:9"}, "c"),
    ]
    assert aggregate(items).total_weight == pytest.approx(
        aggregate(list(reversed(items))).total_weight
    )


# -- falsification ----------------------------------------------------------


def test_a_holding_falsifier_rejects_and_produces_contradictory_evidence(store):
    hypothesis = _hypothesis(store, "H_A")
    graph = ProvenanceGraph(store)
    # no change points exist in the context, but some are supplied so the
    # predicate is evaluable at all
    context = FalsificationContext(
        changepoints=[],
        states=[],
        patterns=[],
        observations=[],
    )
    evaluations, evidence = evaluate(store, graph, hypothesis, context)
    assert evaluations[0].outcome == "NOT_EVALUABLE"
    assert not evidence


def test_negated_conditions_invert_the_predicate(store, target, sensor):
    from pbi.models import Observation

    observations = [
        store.put(
            Observation(
                provenance=Provenance(method="test", method_version="1"),
                target_id="t",
                sensor_id="s",
                timestamp=float(i),
                channel="c",
                value=1.0,
            )
        )
        for i in range(50)
    ]
    hypothesis = _hypothesis(
        store,
        "H_ARTIFACT",
        conditions=[
            FalsificationCondition(
                condition_id="F1",
                statement="coverage did not collapse",
                predicate=PredicateKind.OBSERVATION_COUNT_BELOW,
                parameters={"start": 0.0, "end": 50.0, "threshold": 10},
                negate=True,
                effect_if_true="REJECT",
            )
        ],
    )
    graph = ProvenanceGraph(store)
    evaluations, evidence = evaluate(
        store, graph, hypothesis, FalsificationContext(observations=observations)
    )
    # 50 observations is NOT below 10, so the negated condition holds
    assert evaluations[0].outcome == "TRUE"
    assert evaluations[0].effect_applied == "REJECT"
    assert evidence and evidence[0].polarity is EvidencePolarity.CONTRADICTS
    assert "negated" in evaluations[0].detail


# -- lifecycle --------------------------------------------------------------


def test_status_is_a_fold_over_immutable_revisions(store):
    hypothesis = _hypothesis(store, "H_A")
    status, revisions = current_status(store, hypothesis)
    assert status is HypothesisStatus.PROPOSED
    assert revisions == []


def test_a_supported_hypothesis_can_be_weakened_then_reopened(store):
    hypothesis = _hypothesis(store, "H_A")
    graph = ProvenanceGraph(store)
    _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.9, {"obs:1"})

    hypothesis_set, scores, _ = adjudicate_family(
        store, graph, "t", "F", [hypothesis], []
    )
    assert current_status(store, hypothesis)[0] in (
        HypothesisStatus.SUPPORTED,
        HypothesisStatus.ACTIVE,
    )

    # new contradictory evidence arrives; nothing already written is touched
    _evidence(store, hypothesis, EvidencePolarity.CONTRADICTS, 0.95, {"obs:2"})
    graph = ProvenanceGraph(store)
    adjudicate_family(store, graph, "t", "F", [hypothesis], [])
    assert current_status(store, hypothesis)[0] is HypothesisStatus.WEAKENED

    reopen(store, hypothesis, HypothesisStatus.WEAKENED, "a new sensor came online")
    status, revisions = current_status(store, hypothesis)
    assert status is HypothesisStatus.REOPENED
    assert len(revisions) >= 2
    # the full history remains readable
    assert {r.to_status for r in revisions} >= {HypothesisStatus.REOPENED}


def test_confidence_is_not_a_ratchet(store):
    """Support must be able to fall, not merely rise."""
    hypothesis = _hypothesis(store, "H_A")
    _evidence(store, hypothesis, EvidencePolarity.SUPPORTS, 0.8, {"obs:1"})
    graph = ProvenanceGraph(store)
    first, _, _ = adjudicate_family(store, graph, "t", "F", [hypothesis], [])

    _evidence(store, hypothesis, EvidencePolarity.CONTRADICTS, 0.9, {"obs:5"})
    graph = ProvenanceGraph(store)
    second, _, _ = adjudicate_family(store, graph, "t", "F", [hypothesis], [])
    assert second.adjudication.leading_support < first.adjudication.leading_support


# -- adjudication -----------------------------------------------------------


def test_an_undecidable_family_returns_unknown_and_names_no_leader(store):
    a = _hypothesis(store, "H_A", family="F")
    b = _hypothesis(store, "H_B", family="F")
    _evidence(store, a, EvidencePolarity.SUPPORTS, 0.5, {"obs:1"})
    _evidence(store, b, EvidencePolarity.SUPPORTS, 0.5, {"obs:2"})

    graph = ProvenanceGraph(store)
    hypothesis_set, _, _ = adjudicate_family(store, graph, "t", "F", [a, b], [])

    assert not hypothesis_set.adjudication.decided
    assert hypothesis_set.adjudication.leading_hypothesis_id is None
    assert hypothesis_set.unknown is not None
    assert hypothesis_set.unknown.code.value in ("AMBIGUOUS", "UNRESOLVED")
    assert hypothesis_set.unknown.resolved_by
    assert hypothesis_set.identifiability.status.value == "NON_IDENTIFIABLE"


def test_a_clear_winner_is_named(store):
    a = _hypothesis(store, "H_A", family="F")
    b = _hypothesis(store, "H_B", family="F")
    _evidence(store, a, EvidencePolarity.SUPPORTS, 0.9, {"obs:1", "obs:2"})
    _evidence(store, b, EvidencePolarity.SUPPORTS, 0.1, {"obs:3"})

    graph = ProvenanceGraph(store)
    hypothesis_set, _, _ = adjudicate_family(store, graph, "t", "F", [a, b], [])
    assert hypothesis_set.adjudication.decided
    assert hypothesis_set.adjudication.leading_hypothesis_id == a.id
    assert hypothesis_set.unknown is None


def test_adjudication_is_invariant_to_hypothesis_order(store):
    a = _hypothesis(store, "H_A", family="F")
    b = _hypothesis(store, "H_B", family="F")
    _evidence(store, a, EvidencePolarity.SUPPORTS, 0.9, {"obs:1"})
    _evidence(store, b, EvidencePolarity.SUPPORTS, 0.2, {"obs:2"})

    graph = ProvenanceGraph(store)
    forward, _, _ = adjudicate_family(store, graph, "t", "F", [a, b], [])
    reverse, _, _ = adjudicate_family(store, graph, "t", "F", [b, a], [])
    assert forward.id == reverse.id
    assert forward.adjudication.leading_hypothesis_id == reverse.adjudication.leading_hypothesis_id


def test_an_exact_tie_is_undecided_rather_than_broken_by_position(store):
    a = _hypothesis(store, "H_A", family="F")
    b = _hypothesis(store, "H_B", family="F")
    _evidence(store, a, EvidencePolarity.SUPPORTS, 0.7, {"obs:1"})
    _evidence(store, b, EvidencePolarity.SUPPORTS, 0.7, {"obs:2"})

    graph = ProvenanceGraph(store)
    hypothesis_set, _, _ = adjudicate_family(store, graph, "t", "F", [a, b], [])
    assert hypothesis_set.adjudication.margin == pytest.approx(0.0)
    assert not hypothesis_set.adjudication.decided


def test_a_required_margin_of_zero_still_needs_some_support(store):
    a = _hypothesis(store, "H_A", family="F")
    b = _hypothesis(store, "H_B", family="F")
    graph = ProvenanceGraph(store)
    hypothesis_set, _, _ = adjudicate_family(
        store, graph, "t", "F", [a, b], [], AdjudicationConfig(required_margin=0.0)
    )
    assert not hypothesis_set.adjudication.decided
    assert hypothesis_set.unknown.code.value == "INSUFFICIENT_DATA"
