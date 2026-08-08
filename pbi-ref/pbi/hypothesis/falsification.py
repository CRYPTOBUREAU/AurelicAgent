"""Evaluation of falsification conditions against the artifact store.

Each predicate is a small, total function over artifacts that were produced
independently of the hypothesis under test.  Three outcomes are possible and
all three are recorded: ``TRUE`` (the condition holds and the stated effect is
applied), ``FALSE`` (it does not), and ``NOT_EVALUABLE`` (the artifacts needed
to decide it do not exist).

``NOT_EVALUABLE`` is not a pass.  A hypothesis whose falsifiers are all
non-evaluable has not survived anything, and the adjudicator treats it as
untested rather than as unfalsified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..models import (
    BehavioralState,
    ChangePoint,
    Evidence,
    EvidencePolarity,
    FalsificationCondition,
    FalsificationEvaluation,
    Hypothesis,
    Observation,
    Pattern,
    PatternType,
    PredicateKind,
    Provenance,
    Relationship,
    Uncertainty,
)
from ..provenance import ArtifactStore, ProvenanceGraph

METHOD = "hypothesis.falsify"
METHOD_VERSION = "1.0.0"

Outcome = Literal["TRUE", "FALSE", "NOT_EVALUABLE"]


@dataclass
class FalsificationContext:
    """Artifacts available to predicates."""

    changepoints: list[ChangePoint] = field(default_factory=list)
    states: list[BehavioralState] = field(default_factory=list)
    patterns: list[Pattern] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    windows: list[tuple[float, float]] = field(default_factory=list)


def _nearest_changepoint(context: FalsificationContext, time: float) -> ChangePoint | None:
    if not context.changepoints:
        return None
    return min(context.changepoints, key=lambda cp: (abs(cp.time - time), cp.id))


def _evaluate_predicate(
    condition: FalsificationCondition, context: FalsificationContext
) -> tuple[Outcome, str]:
    params = condition.parameters
    kind = condition.predicate

    if kind is PredicateKind.CHANGEPOINT_ABSENT_IN_WINDOW:
        start, end = float(params["start"]), float(params["end"])
        hits = [cp for cp in context.changepoints if start <= cp.time <= end]
        if not context.changepoints:
            return "NOT_EVALUABLE", "no change points were computed for this target"
        return (
            ("TRUE", f"no change point in [{start:.0f}, {end:.0f}]")
            if not hits
            else ("FALSE", f"{len(hits)} change point(s) in [{start:.0f}, {end:.0f}]")
        )

    if kind is PredicateKind.STATE_LABELS_EQUAL:
        by_id = {s.id: s for s in context.states}
        left = by_id.get(str(params.get("from_state_id")))
        if left is None:
            return "NOT_EVALUABLE", "referenced state is absent from the store"
        if "expected_label" in params:
            equal = left.label == params["expected_label"]
            return (
                "TRUE" if equal else "FALSE",
                f"state label {left.label!r} vs expected {params['expected_label']!r}",
            )
        right = by_id.get(str(params.get("to_state_id")))
        if right is None:
            return "NOT_EVALUABLE", "referenced state is absent from the store"
        equal = left.label == right.label
        return (
            "TRUE" if equal else "FALSE",
            f"state labels {left.label!r} and {right.label!r}",
        )

    if kind is PredicateKind.FEATURE_SHIFT_BELOW:
        cp = _nearest_changepoint(context, float(params["time"]))
        if cp is None or cp.before_level is None:
            return "NOT_EVALUABLE", "no change point with a defined pre-change level"
        denom = abs(cp.before_level)
        if denom < 1e-12:
            return "NOT_EVALUABLE", "pre-change level is zero; relative shift undefined"
        ratio = cp.magnitude / denom
        threshold = float(params["ratio"])
        return (
            "TRUE" if ratio < threshold else "FALSE",
            f"relative shift {ratio:.3f} vs threshold {threshold:.3f}",
        )

    if kind is PredicateKind.ANOMALY_RATE_ABOVE:
        start, end = float(params["start"]), float(params["end"])
        windows = [w for w in context.windows if start <= w[0] <= end]
        if not windows:
            return "NOT_EVALUABLE", "no feature windows in range"
        anomalous = {
            p.window_start
            for p in context.patterns
            if p.pattern_type is PatternType.ANOMALY and start <= p.window_start <= end
        }
        rate = len(anomalous) / len(windows)
        threshold = float(params["threshold"])
        return (
            "TRUE" if rate > threshold else "FALSE",
            f"anomalous window rate {rate:.3f} vs threshold {threshold:.3f} "
            f"over {len(windows)} window(s)",
        )

    if kind is PredicateKind.OBSERVATION_COUNT_BELOW:
        start, end = float(params["start"]), float(params["end"])
        count = sum(1 for o in context.observations if start <= o.timestamp < end)
        threshold = float(params["threshold"])
        if not context.observations:
            return "NOT_EVALUABLE", "no observations available"
        return (
            "TRUE" if count < threshold else "FALSE",
            f"{count} observation(s) in [{start:.0f}, {end:.0f}) vs threshold {threshold:.0f}",
        )

    if kind is PredicateKind.PERIODICITY_PERSISTS_ACROSS:
        time = float(params["time"])
        period = float(params["period_s"])
        tolerance = float(params.get("tolerance", 0.2))
        # Bounded: "the old period is still there afterwards" is a claim about
        # the span immediately after the change.  An unbounded search finds the
        # old period again in any later regime that happens to resemble the
        # first, and rejects a correct hypothesis for the wrong reason.
        horizon = float(params.get("end", time + 1200.0))
        after = [
            p
            for p in context.patterns
            if p.pattern_type is PatternType.PERIODICITY
            and time <= p.window_start < horizon
        ]
        if not after:
            return (
                "NOT_EVALUABLE",
                f"no periodicity detected in [{time:.0f}, {horizon:.0f})",
            )
        for pattern in after:
            observed = pattern.measurements.get("period_s")
            if observed is None:
                continue
            if abs(float(observed) - period) / max(period, 1e-9) <= tolerance:
                return (
                    "TRUE",
                    f"periodicity at {float(observed):.1f}s persists in "
                    f"[{time:.0f}, {horizon:.0f}) (pre-change period {period:.1f}s, "
                    f"tolerance {tolerance:.0%})",
                )
        return (
            "FALSE",
            f"no periodicity within {tolerance:.0%} of {period:.1f}s in "
            f"[{time:.0f}, {horizon:.0f})",
        )

    if kind is PredicateKind.RELATIONSHIP_SURVIVES_CONTROL:
        by_id = {r.id: r for r in context.relationships}
        relationship = by_id.get(str(params.get("relationship_id")))
        if relationship is None:
            return "NOT_EVALUABLE", "referenced relationship is absent from the store"
        survives = not relationship.confounding.confounding_plausible
        return (
            "TRUE" if survives else "FALSE",
            f"largest attenuation {relationship.confounding.largest_attenuation:.3f}",
        )

    return "NOT_EVALUABLE", f"no implementation for predicate {kind.value}"


def evaluate(
    store: ArtifactStore,
    graph: ProvenanceGraph,
    hypothesis: Hypothesis,
    context: FalsificationContext,
) -> tuple[list[FalsificationEvaluation], list[Evidence]]:
    """Run every falsifier of ``hypothesis``; return evaluations and evidence.

    A condition that holds produces contradictory :class:`Evidence` as well as
    an evaluation record, so falsification flows into the same evidence
    accounting as support and cannot be lost.
    """
    evaluations: list[FalsificationEvaluation] = []
    evidence: list[Evidence] = []

    for condition in hypothesis.falsification_conditions:
        raw_outcome, detail = _evaluate_predicate(condition, context)
        if raw_outcome == "NOT_EVALUABLE":
            outcome: Outcome = "NOT_EVALUABLE"
            holds = False
        else:
            holds = (raw_outcome == "TRUE") != condition.negate
            outcome = "TRUE" if holds else "FALSE"

        effect = condition.effect_if_true if holds else "NONE"
        evaluation = FalsificationEvaluation(
            provenance=Provenance(
                method=METHOD,
                method_version=METHOD_VERSION,
                parameters={
                    "condition_id": condition.condition_id,
                    "predicate": condition.predicate.value,
                    "negate": condition.negate,
                    **{k: v for k, v in condition.parameters.items()},
                },
                inputs=[hypothesis.ref(role="hypothesis_under_test")],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=1.0 if outcome != "NOT_EVALUABLE" else 0.0,
                basis=(
                    "predicate evaluation is deterministic given the artifact store; "
                    "confidence here reflects evaluability, not the truth of the "
                    "hypothesis"
                ),
                calibrated=False,
            ),
            hypothesis_id=hypothesis.id,
            condition_id=condition.condition_id,
            predicate=condition.predicate,
            outcome=outcome,
            detail=(
                f"{condition.statement} [{'negated; ' if condition.negate else ''}"
                f"predicate {raw_outcome}: {detail}]"
            ),
            effect_applied=effect,  # type: ignore[arg-type]
        )
        store.put(evaluation)
        evaluations.append(evaluation)

        if holds:
            from ..evidence import attach

            evidence.append(
                attach(
                    store,
                    graph,
                    hypothesis,
                    evaluation,
                    EvidencePolarity.CONTRADICTS,
                    weight=0.9 if effect == "REJECT" else 0.5,
                    rationale=(
                        f"falsification condition {condition.condition_id} holds: "
                        f"{condition.statement}"
                    ),
                )
            )
    return evaluations, evidence
