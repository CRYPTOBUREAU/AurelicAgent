"""Assembly of the PBI assessment.

The assessment is a *report*, not a verdict.  Its sections are kept in the
order PBI-ARCH-001 §19 gives them, and the separation between OBSERVED,
DETECTED, INFERRED and HYPOTHESES is preserved in the object itself rather
than only in the rendering: a consumer reading the JSON cannot accidentally
mix a detection with an inference, because they are different lists of
different types carrying different levels.

Confidence is reported per epistemic level and never pooled.
"""

from __future__ import annotations

from ..evidence import support_and_contradiction
from ..hypothesis import current_status
from ..ids import canonical_json, digest
from ..models import (
    Artifact,
    BehavioralFingerprint,
    BehavioralRegime,
    BehavioralState,
    ChangePoint,
    CompetingSetSummary,
    ConfidenceSection,
    DetectedItem,
    EpistemicLevel,
    FalsificationEvaluation,
    Hypothesis,
    HypothesisSet,
    HypothesisSummary,
    Identifiability,
    IdentifiabilityStatus,
    InferredItem,
    Observability,
    Observation,
    ObservationInvalidation,
    ObservedSection,
    Pattern,
    PBIAssessment,
    Provenance,
    ProvenanceSection,
    Relationship,
    StateTransition,
    Uncertainty,
    Unknown,
    UnknownCode,
)
from ..provenance import ArtifactStore, ProvenanceGraph

METHOD = "assessment.build"
METHOD_VERSION = "1.1.0"


def _detected_item(artifact: Artifact, summary: str) -> DetectedItem:
    detection = getattr(artifact, "detection", None)
    uncertainty = artifact.uncertainty
    return DetectedItem(
        artifact_id=artifact.id,
        kind=artifact.kind,
        level=artifact.level,
        summary=summary,
        method=artifact.provenance.method,
        method_version=artifact.provenance.method_version,
        confidence=uncertainty.confidence if uncertainty else 0.0,
        confidence_basis=uncertainty.basis if uncertainty else "none recorded",
        limitations=list(detection.limitations) if detection else [],
    )


def _inferred_item(artifact: Artifact, summary: str, competing: list[str]) -> InferredItem:
    uncertainty = artifact.uncertainty
    return InferredItem(
        artifact_id=artifact.id,
        kind=artifact.kind,
        level=artifact.level,
        summary=summary,
        confidence=uncertainty.confidence if uncertainty else 0.0,
        confidence_basis=uncertainty.basis if uncertainty else "none recorded",
        competing_interpretations=competing,
    )


def build(
    store: ArtifactStore,
    graph: ProvenanceGraph,
    target_id: str,
    window: tuple[float, float],
    observations: list[Observation],
    observability: Observability,
    patterns: list[Pattern],
    changepoints: list[ChangePoint],
    relationships: list[Relationship],
    regimes: list[BehavioralRegime],
    states: list[BehavioralState],
    transitions: list[StateTransition],
    hypotheses: list[Hypothesis],
    hypothesis_sets: list[HypothesisSet],
    evaluations: list[FalsificationEvaluation],
    fingerprint: BehavioralFingerprint | None = None,
    extra_unknowns: list[Unknown] | None = None,
) -> PBIAssessment:
    """Assemble the assessment for one target and window."""
    invalidations = [
        inv
        for inv in store.of_kind(ObservationInvalidation)
        if inv.target_id == target_id
    ]

    observed = ObservedSection(
        target_id=target_id,
        window_start=window[0],
        window_end=window[1],
        n_observations=len(observations),
        n_invalidated=len(invalidations),
        channels=sorted({o.channel for o in observations}),
        sensors=sorted({o.sensor_id for o in observations}),
        observability=observability,
    )

    detected = [
        _detected_item(p, f"{p.pattern_type.value}: {p.description}")
        for p in sorted(patterns, key=lambda p: (p.window_start, p.id))
    ] + [
        _detected_item(
            cp,
            f"change in {cp.feature_name} at t={cp.time:.0f}s "
            f"(+/- {cp.time_uncertainty_s:.0f}s), {cp.direction.lower()} "
            f"by {cp.magnitude:.4g}",
        )
        for cp in sorted(changepoints, key=lambda c: (c.time, c.id))
    ]

    inferred = [
        _inferred_item(
            r,
            f"{r.relationship_type.value} {r.left} ~ {r.right}: r={r.coefficient:.3f} "
            f"at lag {r.lag_s:.0f}s",
            [r.identifiability.reason] if r.identifiability else [],
        )
        for r in sorted(relationships, key=lambda r: r.id)
    ] + [
        _inferred_item(
            reg,
            f"{reg.label}: similarity class over {reg.n_members} segment(s)",
            [],
        )
        for reg in sorted(regimes, key=lambda r: r.label)
    ] + [
        _inferred_item(
            s,
            f"[{s.span_start:.0f}, {s.span_end:.0f}] estimated as {s.label}",
            list(s.competing_interpretations),
        )
        for s in sorted(states, key=lambda s: (s.span_start, s.id))
    ] + [
        _inferred_item(
            t,
            f"{t.from_label} -> {t.to_label} at t={t.time:.0f}s",
            [],
        )
        for t in sorted(transitions, key=lambda t: (t.time, t.id))
    ]

    hypothesis_summaries: list[HypothesisSummary] = []
    for hypothesis in sorted(hypotheses, key=lambda h: h.label):
        support, contradiction = support_and_contradiction(graph, hypothesis.id)
        status, _ = current_status(store, hypothesis)
        mine = [e for e in evaluations if e.hypothesis_id == hypothesis.id]
        hypothesis_summaries.append(
            HypothesisSummary(
                hypothesis_id=hypothesis.id,
                label=hypothesis.label,
                statement=hypothesis.statement,
                status=status.value,
                support=support.total_weight,
                contradiction=contradiction.total_weight,
                independent_basis=support.independent_basis,
                supporting_evidence_ids=support.counted,
                contradictory_evidence_ids=contradiction.counted,
                falsification_conditions=[
                    f"{c.condition_id}: {c.statement}"
                    for c in hypothesis.falsification_conditions
                ],
                falsification_results=[
                    f"{e.condition_id} -> {e.outcome} ({e.effect_applied})" for e in mine
                ],
            )
        )

    competing = [
        CompetingSetSummary(
            set_id=hs.id,
            family=hs.family,
            hypothesis_ids=list(hs.hypothesis_ids),
            decided=hs.adjudication.decided,
            leading_hypothesis_id=hs.adjudication.leading_hypothesis_id,
            margin=hs.adjudication.margin,
            required_margin=hs.adjudication.required_margin,
            note=hs.adjudication.note,
            unknown=hs.unknown,
        )
        for hs in sorted(hypothesis_sets, key=lambda h: h.family)
    ]

    unknowns: list[Unknown] = list(extra_unknowns or [])
    unknowns.extend(hs.unknown for hs in hypothesis_sets if hs.unknown is not None)
    unknowns.extend(s.unknown for s in states if s.unknown is not None)
    if fingerprint is not None:
        unknowns.extend(fingerprint.unknowns)
    if not hypothesis_sets:
        unknowns.append(
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement="no hypothesis family could be constructed for this target",
                blocking_factors=["no state transition and no undecided span"],
                resolved_by=["a longer observation window", "a detectable change"],
            )
        )

    decided_sets = [hs for hs in hypothesis_sets if hs.adjudication.decided]
    margins = [hs.adjudication.margin for hs in hypothesis_sets]
    identifiability = Identifiability(
        status=(
            IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE
            if decided_sets
            else IdentifiabilityStatus.NON_IDENTIFIABLE
        ),
        discriminating_power=float(sum(margins) / len(margins)) if margins else 0.0,
        candidates_considered=sorted(h.label for h in hypotheses),
        confounders_present=sorted(
            {
                c
                for r in relationships
                for c in r.identifiability.confounders_present
                if r.identifiability
            }
        ),
        reason=(
            f"{len(decided_sets)} of {len(hypothesis_sets)} hypothesis families were "
            "separable by the available observations"
            if hypothesis_sets
            else "no hypothesis families were constructed"
        ),
    )

    by_level: dict[str, float] = {}
    for level, group in (
        (EpistemicLevel.O1, [*patterns, *changepoints]),
        (EpistemicLevel.O2, [*relationships, *regimes]),
        (EpistemicLevel.O3, [*states, *transitions]),
        (EpistemicLevel.O4, hypothesis_sets),
    ):
        values = [a.uncertainty.confidence for a in group if a.uncertainty]
        if values:
            by_level[level.value] = float(sum(values) / len(values))

    confidence = ConfidenceSection(
        by_level=by_level,
        calibrated=False,
        basis=(
            "mean confidence of the artifacts at each level, reported separately. "
            "Levels are not commensurable and are deliberately not pooled into a "
            "single figure."
        ),
        caveats=[
            "no confidence in this assessment is calibrated against an external "
            "frequency; see experiments/blind_eval.py for measured calibration error",
            "confidence at one level says nothing about confidence at another",
        ],
    )

    included: list[Artifact] = [
        *patterns, *changepoints, *relationships, *regimes, *states,
        *transitions, *hypotheses, *hypothesis_sets, *evaluations,
    ]
    if fingerprint is not None:
        included.append(fingerprint)

    method_versions: dict[str, str] = {}
    for artifact in included:
        method_versions[artifact.provenance.method] = artifact.provenance.method_version

    provenance_section = ProvenanceSection(
        run_id=store.run_id,
        code_version="pbi-ref/0.1.0",
        method_versions=dict(sorted(method_versions.items())),
        parameter_digest=digest(
            sorted(
                canonical_json(
                    [
                        a.provenance.method,
                        a.provenance.method_version,
                        a.provenance.parameters,
                    ]
                )
                for a in included
            )
        ),
        input_digest=digest(sorted(o.id for o in observations)),
        n_artifacts=len(included),
        reproducible=True,
        note=(
            "identical observations, method versions and parameters reproduce this "
            "assessment's artifact ids exactly; ids are content digests"
        ),
    )

    falsification = [
        f"{e.condition_id} on {e.hypothesis_id[:14]}: {e.outcome} -> {e.effect_applied}"
        for e in sorted(evaluations, key=lambda e: (e.hypothesis_id, e.condition_id))
    ]

    assessment = PBIAssessment(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={"window": list(window)},
            inputs=[a.ref(role="assessed_artifact") for a in included],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=0.0,
            basis=(
                "an assessment carries no confidence of its own; it is a lateral "
                "aggregate of artifacts that carry theirs. A single number here "
                "would imply the levels are commensurable."
            ),
            calibrated=False,
        ),
        target_id=target_id,
        observed=observed,
        detected=detected,
        inferred=inferred,
        hypotheses=hypothesis_summaries,
        competing_hypotheses=competing,
        identifiability=identifiability,
        unknowns=unknowns,
        falsification=falsification,
        confidence=confidence,
        provenance_section=provenance_section,
        fingerprint_id=fingerprint.id if fingerprint else None,
    )
    store.put(assessment)
    return assessment
