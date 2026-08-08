"""``pbi explain`` — reconstruction of the evidentiary chain.

This is the capability PBI-ARCH-001 §25 marks as core rather than cosmetic, so
it is built on the provenance edges themselves rather than on a parallel
bookkeeping structure that could drift out of step with them.  If an artifact
is reachable in the explanation, the store has an edge for it; if the store
has no edge, nothing appears, and the gap is visible.
"""

from __future__ import annotations

from ..models import (
    Evidence,
    EvidencePolarity,
    FalsificationEvaluation,
    Hypothesis,
    HypothesisSet,
    PBIAssessment,
)
from ..provenance import ArtifactStore, ProvenanceGraph, render_tree


def explain_assessment(
    store: ArtifactStore,
    assessment_id: str,
    max_depth: int = 5,
    max_children: int = 3,
) -> str:
    """Render the full evidentiary chain beneath an assessment."""
    graph = ProvenanceGraph(store)
    artifact = store.get(assessment_id)
    if not isinstance(artifact, PBIAssessment):
        # any artifact can be explained; assessments just get the rich view
        return render_tree(graph.lineage_tree(assessment_id, max_depth, max_children))

    assessment = artifact
    out: list[str] = []
    out.append("=" * 78)
    out.append(f"EXPLANATION OF {assessment.id}")
    out.append(f"target={assessment.target_id}  level={assessment.level.value}")
    out.append("=" * 78)

    out.append("")
    out.append("Assessment")

    sets = {
        s.id: s
        for s in store.of_kind(HypothesisSet)
        if s.id in {c.set_id for c in assessment.competing_hypotheses}
    }
    hypotheses = {h.id: h for h in store.of_kind(Hypothesis)}
    evaluations = store.of_kind(FalsificationEvaluation)
    all_evidence = store.of_kind(Evidence)

    for competing in assessment.competing_hypotheses:
        hypothesis_set = sets.get(competing.set_id)
        out.append(f" ├── HypothesisSet {competing.family}")
        if hypothesis_set is not None:
            out.append(
                f" │     adjudication: decided={hypothesis_set.adjudication.decided} "
                f"margin={hypothesis_set.adjudication.margin:.3f} "
                f"(required {hypothesis_set.adjudication.required_margin:.3f})"
            )
            if hypothesis_set.unknown:
                out.append(
                    f" │     {hypothesis_set.unknown.code.value}: "
                    f"{hypothesis_set.unknown.statement}"
                )
        for hypothesis_id in competing.hypothesis_ids:
            hypothesis = hypotheses.get(hypothesis_id)
            if hypothesis is None:
                continue
            leading = " (leading)" if hypothesis_id == competing.leading_hypothesis_id else ""
            out.append(f" │  ├── {hypothesis.label}{leading}")
            out.append(f" │  │     {hypothesis.statement}")

            mine = [e for e in all_evidence if e.hypothesis_id == hypothesis_id]
            for polarity in (EvidencePolarity.SUPPORTS, EvidencePolarity.CONTRADICTS):
                items = [e for e in mine if e.polarity is polarity]
                if not items:
                    continue
                out.append(f" │  │  ├── {polarity.value}")
                for evidence in sorted(items, key=lambda e: (-e.weight, e.id)):
                    out.append(
                        f" │  │  │   ├── Evidence {evidence.id[:16]} "
                        f"w={evidence.weight:.2f} basis={evidence.basis_size} obs"
                    )
                    out.append(f" │  │  │   │     {evidence.rationale}")
                    source = store.try_get(evidence.source_artifact_id)
                    if source is None:
                        continue
                    tree = graph.lineage_tree(source.id, max_depth, max_children)
                    for line in render_tree(tree).splitlines():
                        out.append(f" │  │  │   │     {line}")

            mine_evals = [e for e in evaluations if e.hypothesis_id == hypothesis_id]
            for evaluation in mine_evals:
                out.append(
                    f" │  │  └── Falsification {evaluation.condition_id}: "
                    f"{evaluation.outcome} -> {evaluation.effect_applied}"
                )
                out.append(f" │  │        {evaluation.detail}")

    if assessment.unknowns:
        out.append(" └── UNKNOWNS")
        for unknown in assessment.unknowns:
            out.append(f"      ├── {unknown.code.value}: {unknown.statement}")
            for resolver in unknown.resolved_by[:2]:
                out.append(f"      │     would be resolved by: {resolver}")

    out.append("")
    out.append("ASSUMPTIONS ACTIVE ANYWHERE IN THIS CHAIN")
    for assumption in graph.active_assumptions(assessment.id):
        out.append(f"  - {assumption.name}: {assumption.statement}")
        if assumption.violated_if:
            out.append(f"      violated if: {assumption.violated_if}")

    out.append("")
    out.append("METHOD VERSIONS IN THIS CHAIN")
    for method, version in sorted(graph.method_versions(assessment.id).items()):
        out.append(f"  {method} v{version}")

    out.append("")
    roots = graph.root_observations(assessment.id)
    out.append(f"ROOT OBSERVATIONS: {len(roots)}")
    out.append(f"  first: {roots[0] if roots else '(none)'}")
    out.append(f"  last:  {roots[-1] if roots else '(none)'}")
    out.append("")
    return "\n".join(out)


def why_hypothesis(store: ArtifactStore, hypothesis_id: str) -> str:
    """Answer 'why does this hypothesis exist?' for a single hypothesis."""
    graph = ProvenanceGraph(store)
    hypothesis = store.get(hypothesis_id)
    assert isinstance(hypothesis, Hypothesis)

    out = [
        f"HYPOTHESIS {hypothesis.label}",
        f"  statement:  {hypothesis.statement}",
        f"  generator:  {hypothesis.generator} "
        f"v{hypothesis.provenance.method_version}",
        f"  family:     {hypothesis.family}",
        f"  scope:      [{hypothesis.scope_start:.0f}, {hypothesis.scope_end:.0f}]",
        "",
        "IT EXISTS BECAUSE OF THESE ARTIFACTS:",
    ]
    out.append(render_tree(graph.lineage_tree(hypothesis.id, max_depth=4, max_children=3)))

    supporting = graph.supporting_evidence(hypothesis_id)
    contradicting = graph.contradicting_evidence(hypothesis_id)
    out.append("")
    out.append(f"SUPPORTING EVIDENCE ({len(supporting)})")
    for evidence in supporting:
        out.append(f"  + {evidence.rationale} (w={evidence.weight:.2f})")
    out.append(f"CONTRADICTORY EVIDENCE ({len(contradicting)})")
    for evidence in contradicting:
        out.append(f"  - {evidence.rationale} (w={evidence.weight:.2f})")
    out.append("")
    out.append("FALSIFICATION CONDITIONS")
    for condition in hypothesis.falsification_conditions:
        out.append(
            f"  {condition.condition_id}: {condition.statement} "
            f"[{'negated ' if condition.negate else ''}{condition.predicate.value} "
            f"-> {condition.effect_if_true}]"
        )
    out.append("")
    out.append("COMPETING HYPOTHESES")
    for competitor in hypothesis.competes_with:
        out.append(f"  {competitor}")
    roots = graph.root_observations(hypothesis_id)
    out.append("")
    out.append(f"ROOT OBSERVATIONS: {len(roots)}")
    return "\n".join(out)
