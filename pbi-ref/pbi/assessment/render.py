"""Human-readable rendering of a :class:`PBIAssessment`.

The renderer is a projection of the structured object and nothing more.  It
performs no aggregation, invents no adjectives and adds no numbers that are
not present in the artifact.  If a statement appears in the text, the same
statement is present verbatim in the JSON — that constraint is what keeps the
language layer from manufacturing evidence (PBI-ARCH-001 §16).
"""

from __future__ import annotations

from ..models import PBIAssessment


def _rule(title: str) -> str:
    return f"\n{title}\n{'-' * len(title)}"


def render_text(assessment: PBIAssessment) -> str:
    out: list[str] = []
    observed = assessment.observed
    out.append("=" * 78)
    out.append(f"PBI ASSESSMENT  {assessment.id}")
    out.append(
        f"target={assessment.target_id}  "
        f"epistemic_level={assessment.level.value}  "
        f"is_conclusion={assessment.is_conclusion}"
    )
    out.append("=" * 78)

    out.append(_rule("OBSERVED"))
    out.append(
        f"  window            [{observed.window_start:.0f}, {observed.window_end:.0f}]"
    )
    out.append(f"  observations      {observed.n_observations}")
    out.append(f"  invalidated       {observed.n_invalidated}")
    out.append(f"  channels          {', '.join(observed.channels) or '(none)'}")
    out.append(f"  sensors           {', '.join(observed.sensors) or '(none)'}")
    out.append(f"  coverage          {observed.observability.coverage_fraction:.1%}")
    out.append(f"  gaps              {len(observed.observability.gaps)}")
    for limitation in observed.observability.limitations:
        out.append(f"    - {limitation}")

    out.append(_rule(f"DETECTED ({len(assessment.detected)})"))
    for item in assessment.detected:
        out.append(f"  [{item.level.value}] {item.summary}")
        out.append(
            f"        conf={item.confidence:.3f}  {item.method} v{item.method_version}"
        )
        out.append(f"        basis: {item.confidence_basis}")
        for limitation in item.limitations[:2]:
            out.append(f"        limit: {limitation}")

    out.append(_rule(f"INFERRED ({len(assessment.inferred)})"))
    for item in assessment.inferred:
        out.append(f"  [{item.level.value}] {item.summary}   conf={item.confidence:.3f}")
        for competing in item.competing_interpretations[:2]:
            out.append(f"        competing: {competing}")

    out.append(_rule(f"HYPOTHESES ({len(assessment.hypotheses)})"))
    for item in assessment.hypotheses:
        out.append(f"  {item.label}  [{item.status}]")
        out.append(f"        {item.statement}")
        out.append(
            f"        support={item.support:.3f}  contradiction={item.contradiction:.3f}  "
            f"independent observations={item.independent_basis}"
        )
        for condition in item.falsification_conditions:
            out.append(f"        falsifier: {condition}")
        for result in item.falsification_results:
            out.append(f"        result:    {result}")

    out.append(_rule(f"COMPETING_HYPOTHESES ({len(assessment.competing_hypotheses)})"))
    for item in assessment.competing_hypotheses:
        verdict = "DECIDED" if item.decided else "NOT DECIDED"
        out.append(
            f"  {item.family}: {verdict}  margin={item.margin:.3f} "
            f"(required {item.required_margin:.3f})"
        )
        if item.leading_hypothesis_id:
            out.append(f"        leading: {item.leading_hypothesis_id}")
        if item.unknown:
            out.append(f"        {item.unknown.code.value}: {item.unknown.statement}")

    out.append(_rule("IDENTIFIABILITY"))
    ident = assessment.identifiability
    out.append(f"  status            {ident.status.value}")
    out.append(f"  discriminating    {ident.discriminating_power:.3f}")
    out.append(f"  reason            {ident.reason}")
    if ident.confounders_present:
        out.append(f"  confounders       {', '.join(ident.confounders_present)}")

    out.append(_rule(f"UNKNOWN ({len(assessment.unknowns)})"))
    for unknown in assessment.unknowns:
        out.append(f"  {unknown.code.value}: {unknown.statement}")
        for factor in unknown.blocking_factors:
            out.append(f"        blocked by: {factor}")
        for resolver in unknown.resolved_by[:3]:
            out.append(f"        resolved by: {resolver}")

    out.append(_rule(f"FALSIFICATION ({len(assessment.falsification)})"))
    for line in assessment.falsification:
        out.append(f"  {line}")

    out.append(_rule("CONFIDENCE"))
    for level, value in sorted(assessment.confidence.by_level.items()):
        out.append(f"  {level:<5} {value:.3f}")
    out.append(f"  calibrated        {assessment.confidence.calibrated}")
    out.append(f"  basis             {assessment.confidence.basis}")
    for caveat in assessment.confidence.caveats:
        out.append(f"    - {caveat}")

    out.append(_rule("PROVENANCE"))
    section = assessment.provenance_section
    out.append(f"  run_id            {section.run_id}")
    out.append(f"  code_version      {section.code_version}")
    out.append(f"  artifacts         {section.n_artifacts}")
    out.append(f"  input_digest      {section.input_digest}")
    out.append(f"  parameter_digest  {section.parameter_digest}")
    out.append("  methods:")
    for method, version in section.method_versions.items():
        out.append(f"    {method} v{version}")
    if assessment.fingerprint_id:
        out.append(f"  fingerprint       {assessment.fingerprint_id}")
    out.append("")
    return "\n".join(out)


def render_json(assessment: PBIAssessment) -> str:
    return assessment.model_dump_json(indent=2)
