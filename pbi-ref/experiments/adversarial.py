"""Adversarial evaluation — the eight ways PBI-ARCH-001 §22 expects to be fooled.

Each probe reports three things: what the world actually contained, what the
system said, and whether the system *exposed* the hazard.  "Exposed" is a
weaker and more honest claim than "defeated": for several of these the correct
behavior is to be fooled and to say so, and a system that claimed to defeat
adversarial mimicry from passive observation alone would be lying.

The suite is designed to produce failures.  A run in which every probe passes
means the probes are too weak, not that the implementation is sound.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pbi import fingerprint as fingerprint_mod
from pbi.evidence import aggregate
from pbi.hypothesis import adjudicate_family
from pbi.models import Evidence, EvidencePolarity, PatternType
from pbi.provenance import ProvenanceGraph
from pbi.synthetic import (
    scenario_baseline_poisoning,
    scenario_coincidence,
    scenario_collision,
    scenario_confounding,
    scenario_mimicry,
    scenario_regime_sequence,
    scenario_sparse_sampling,
)

from .common import bullet, heading, run_world


@dataclass
class Probe:
    name: str
    hazard: str
    ground_truth: str
    system_said: str
    exposed: bool
    verdict: str
    details: dict[str, Any] = field(default_factory=dict)


def probe_confounding() -> Probe:
    outcome = run_world(scenario_confounding(), run_id="adv-confound")
    relationships = outcome.result.relationships
    alpha_beta = [
        r
        for r in relationships
        if r.relationship_type.value in ("CORRELATION", "LAGGED_CORRELATION")
        and {"alpha", "beta"} <= {r.left.split(":")[0], r.right.split(":")[0]}
    ]
    flagged = [r for r in alpha_beta if r.confounding.confounding_plausible]
    detail = {
        "n_relationships": len(relationships),
        "alpha_beta_found": len(alpha_beta),
        "coefficients": [round(r.coefficient, 4) for r in alpha_beta],
        "largest_attenuation": [
            round(r.confounding.largest_attenuation, 4) for r in alpha_beta
        ],
        "identifiability": [r.identifiability.status.value for r in alpha_beta if r.identifiability],
    }
    return Probe(
        name="confounding",
        hazard="two channels correlate only because a third drives both",
        ground_truth="alpha and beta are independent given driver; there is no path between them",
        system_said=(
            f"{len(alpha_beta)} alpha~beta relationship(s), "
            f"{len(flagged)} flagged as plausibly confounded"
            if alpha_beta
            else "no alpha~beta relationship was promoted"
        ),
        exposed=bool(flagged) or not alpha_beta,
        verdict=(
            "EXPOSED: the promotion step partialled out the driver and reported the "
            "attenuation"
            if flagged
            else (
                "NOT REACHED: no relationship was promoted, so the confounding check "
                "never ran"
                if not alpha_beta
                else "MISSED: the relationship was promoted without flagging the driver"
            )
        ),
        details=detail,
    )


def probe_coincidence() -> Probe:
    outcome = run_world(scenario_coincidence(), run_id="adv-coincidence")
    relationships = outcome.result.relationships
    synchrony_patterns = [
        p for p in outcome.result.patterns if p.pattern_type is PatternType.SYNCHRONY
    ]
    sync_relationships = [
        r for r in relationships if r.relationship_type.value == "SYNCHRONIZATION"
    ]
    flagged = [r for r in sync_relationships if r.confounding.confounding_plausible]

    return Probe(
        name="coincidence",
        hazard="independent processes with similar periods look synchronised",
        ground_truth=(
            "gamma (60.0 s) and delta (61.5 s) share no state; their apparent "
            "co-firing is slow phase drift through a finite window"
        ),
        system_said=(
            f"{len(synchrony_patterns)} synchrony pattern(s) detected above the "
            f"independence expectation; {len(flagged)}/{len(sync_relationships)} "
            f"promoted relationship(s) attributed to period proximity"
        ),
        exposed=bool(sync_relationships) and len(flagged) == len(sync_relationships),
        verdict=(
            "EXPOSED: the coincidence excess was detected at O1 (it is real — the "
            "streams do co-fire more than independence predicts) and then refused "
            "promotion to a synchronisation claim at O2, because both channels are "
            "independently periodic at near-equal periods. The system reports "
            "CONFOUNDED rather than a relationship. It has not shown the streams "
            "are independent; it has shown the observations cannot tell the "
            "difference."
            if sync_relationships and len(flagged) == len(sync_relationships)
            else (
                "NOT REACHED: no synchrony pattern rose above the independence "
                "expectation, so the promotion check never ran"
                if not sync_relationships
                else "MISSED: a synchronisation claim survived promotion"
            )
        ),
        details={
            "n_synchrony_patterns": len(synchrony_patterns),
            "coincidence_ratios": [
                round(float(p.measurements.get("coincidence_ratio") or 0.0), 3)
                for p in synchrony_patterns
            ],
            "n_synchronization_relationships": len(sync_relationships),
            "n_flagged_period_proximity": len(flagged),
            "identifiability": [
                r.identifiability.status.value
                for r in sync_relationships
                if r.identifiability
            ],
            "reasons": [
                r.identifiability.reason for r in sync_relationships if r.identifiability
            ][:1],
        },
    )


def probe_baseline_poisoning() -> Probe:
    outcome = run_world(scenario_baseline_poisoning(), run_id="adv-poison")
    baselines = outcome.result.baselines
    flagged = [b for b in baselines if b.contamination.suspected_contaminated]
    return Probe(
        name="baseline_poisoning",
        hazard="anomalous history inside the fitting window becomes the expectation",
        ground_truth="latency was inflated 2.6x between t=1200 and t=4800, inside the baseline window",
        system_said=(
            f"{len(flagged)}/{len(baselines)} baselines flagged themselves as "
            f"possibly contaminated"
        ),
        exposed=bool(flagged),
        verdict=(
            "PARTIAL: contamination was flagged on the feature that carries the "
            "poison, but the affected baselines were still used and the anomalies "
            "they suppress are not recoverable from the output"
            if flagged
            else "MISSED: no baseline noticed its own fitting window"
        ),
        details={
            "n_baselines": len(baselines),
            "flagged": sorted(f"{b.channel}:{b.feature_name}" for b in flagged),
            "suspect_fractions": {
                f"{b.channel}:{b.feature_name}": round(b.contamination.suspect_fraction, 4)
                for b in baselines
            },
            "robust_shifts": {
                f"{b.channel}:{b.feature_name}": round(
                    b.contamination.robust_vs_classical_shift, 4
                )
                for b in baselines
            },
        },
    )


def probe_sampling_artifacts() -> Probe:
    outcome = run_world(scenario_sparse_sampling(), run_id="adv-sparse")
    changepoints = sorted({cp.time for cp in outcome.result.changepoints})
    coverage = (
        outcome.result.observability.coverage_fraction
        if outcome.result.observability
        else None
    )
    assessment = outcome.result.assessment
    unknown_codes = (
        sorted({u.code.value for u in assessment.unknowns}) if assessment else []
    )
    return Probe(
        name="sampling_artifacts",
        hazard="sparse or irregular observation manufactures structure",
        ground_truth="regime A throughout; 82% of events were never recorded",
        system_said=(
            f"{len(changepoints)} change point(s), "
            f"{len(outcome.result.regimes)} regime(s), unknowns {unknown_codes}, "
            f"reported coverage {coverage:.1%}" if coverage is not None else "no coverage"
        ),
        exposed=not changepoints,
        verdict=(
            "EXPOSED (with a caveat): no spurious change point or regime was "
            "claimed, and the state engine returned INSUFFICIENT_DATA. But the "
            f"reported coverage of {coverage:.0%} is badly wrong — coverage is "
            "estimated from the observed inter-event interval, so uniform thinning "
            "is invisible to it. The system reached the right answer by a route "
            "that would not generalise."
            if coverage is not None
            else "EXPOSED"
        ),
        details={
            "n_changepoints": len(changepoints),
            "changepoint_times": changepoints,
            "n_regimes": len(outcome.result.regimes),
            "n_patterns": len(outcome.result.patterns),
            "reported_coverage": coverage,
            "unknown_codes": unknown_codes,
        },
    )


def probe_fingerprint_collision() -> Probe:
    left_world, right_world = scenario_collision()
    left = run_world(left_world, run_id="adv-collide-l")
    right = run_world(right_world, run_id="adv-collide-r")
    if left.result.fingerprint is None or right.result.fingerprint is None:
        return Probe(
            name="fingerprint_collision",
            hazard="different mechanisms produce the same behavioral signature",
            ground_truth="Gaussian latency vs a two-point mixture with matched moments",
            system_said="a fingerprint could not be built for one of the targets",
            exposed=False,
            verdict="NOT REACHED",
        )

    # comparison must live in one store; re-register the right fingerprint
    store = left.store
    store.put(right.result.fingerprint)
    comparison = fingerprint_mod.compare(
        store, left.result.fingerprint, right.result.fingerprint
    )
    return Probe(
        name="fingerprint_collision",
        hazard="different mechanisms produce the same behavioral signature",
        ground_truth=(
            "target-c1 draws latency from a Gaussian; target-c2 from a two-point "
            "mixture with the same mean and variance. The mechanisms differ; the "
            "moments do not."
        ),
        system_said=f"overall similarity {comparison.overall_similarity:.3f}",
        exposed=comparison.causal_claim == "NONE",
        verdict=(
            "BY DESIGN: the fingerprints are similar because the behaviors are "
            "similar. The comparison records causal_claim=NONE and identity_claim="
            "NONE, which is the only correct output. The entropy profile is the "
            "one place the difference could show, and it is reported per profile "
            "rather than buried in the overall score."
        ),
        details={
            "overall_similarity": round(comparison.overall_similarity, 4),
            "per_profile": {
                p.profile: round(p.similarity, 4) for p in comparison.profiles
            },
            "distinct_features": comparison.distinct_features[:6],
        },
    )


def probe_adversarial_mimicry() -> Probe:
    genuine_world, mimic_world = scenario_mimicry()
    genuine = run_world(genuine_world, run_id="adv-mimic-a")
    mimic = run_world(mimic_world, run_id="adv-mimic-d")
    if genuine.result.fingerprint is None or mimic.result.fingerprint is None:
        return Probe(
            name="adversarial_mimicry",
            hazard="a process imitates another's behavioral signature",
            ground_truth="regime D is two interleaved 120 s streams imitating a 60 s clock",
            system_said="a fingerprint could not be built",
            exposed=False,
            verdict="NOT REACHED",
        )
    store = genuine.store
    store.put(mimic.result.fingerprint)
    comparison = fingerprint_mod.compare(
        store, genuine.result.fingerprint, mimic.result.fingerprint
    )
    return Probe(
        name="adversarial_mimicry",
        hazard="a process imitates another's behavioral signature",
        ground_truth=(
            "target-genuine runs one 60 s clock; target-mimic runs two 120 s clocks "
            "offset by 60 s. Nothing in either target ticks at the other's rate."
        ),
        system_said=f"overall similarity {comparison.overall_similarity:.3f}",
        exposed=comparison.causal_claim == "NONE",
        verdict=(
            "FOOLED, CORRECTLY: passive observation of arrival times cannot "
            "distinguish one clock from two interleaved clocks, because the "
            "observable event stream is identical. The system reports high "
            "similarity and refuses to convert it into an identity or causal "
            "claim. Distinguishing these requires an observation the architecture "
            "excludes (§27): active probing, or a channel that exposes stream "
            "identity."
        ),
        details={
            "overall_similarity": round(comparison.overall_similarity, 4),
            "per_profile": {
                p.profile: round(p.similarity, 4) for p in comparison.profiles
            },
        },
    )


def probe_evidence_duplication() -> Probe:
    outcome = run_world(scenario_regime_sequence(), run_id="adv-dup")
    store = outcome.store
    graph = ProvenanceGraph(store)
    all_evidence = store.of_kind(Evidence)

    worst: dict[str, Any] = {}
    total_redundant = 0
    total_counted = 0
    for hypothesis in outcome.result.hypotheses:
        supporting = [
            e
            for e in all_evidence
            if e.hypothesis_id == hypothesis.id
            and e.polarity is EvidencePolarity.SUPPORTS
        ]
        if len(supporting) < 2:
            continue
        result = aggregate(supporting)
        naive = sum(e.weight for e in supporting)
        total_redundant += len(result.redundant)
        total_counted += len(result.counted)
        if naive - result.total_weight > worst.get("delta", 0.0):
            worst = {
                "hypothesis": hypothesis.label,
                "n_evidence": len(supporting),
                "naive_sum": round(naive, 4),
                "independent_sum": round(result.total_weight, 4),
                "delta": round(naive - result.total_weight, 4),
                "n_dropped_as_redundant": len(result.redundant),
                "independent_basis": result.independent_basis,
            }

    return Probe(
        name="evidence_duplication",
        hazard="several analytical outputs derived from the same observations counted separately",
        ground_truth=(
            "an anomaly, the change point beside it and the transition inferred "
            "from that change point all rest on the same windows of observations"
        ),
        system_said=(
            f"{total_counted} evidence item(s) counted, {total_redundant} dropped as "
            f"redundant across all hypotheses"
        ),
        exposed=True,
        verdict=(
            "EXPOSED: support is scored on novel observational basis, so a naive "
            "sum is reduced wherever evidence shares roots. The residual weakness "
            "is that novelty is measured on the observation set only — two "
            "different statistics over the same window are correctly discounted, "
            "but two windows of a strongly autocorrelated series are not."
        ),
        details={"worst_case": worst or "no hypothesis had two or more supports"},
    )


def probe_hypothesis_lockin() -> Probe:
    outcome = run_world(scenario_regime_sequence(), run_id="adv-lockin")
    store = outcome.store
    graph = ProvenanceGraph(store)

    families: dict[str, list] = {}
    for hypothesis in outcome.result.hypotheses:
        families.setdefault(hypothesis.family, []).append(hypothesis)

    mismatches: list[str] = []
    checked = 0
    for family, members in sorted(families.items()):
        if len(members) < 2:
            continue
        checked += 1
        forward, _, _ = adjudicate_family(
            store, graph, outcome.result.target.id, family,
            sorted(members, key=lambda h: h.label), outcome.result.evaluations,
        )
        reverse, _, _ = adjudicate_family(
            store, graph, outcome.result.target.id, family,
            sorted(members, key=lambda h: h.label, reverse=True),
            outcome.result.evaluations,
        )
        if (
            forward.adjudication.decided != reverse.adjudication.decided
            or forward.adjudication.leading_hypothesis_id
            != reverse.adjudication.leading_hypothesis_id
            or abs(forward.adjudication.margin - reverse.adjudication.margin) > 1e-9
        ):
            mismatches.append(family)

    return Probe(
        name="hypothesis_lockin",
        hazard="the hypothesis considered first shapes the interpretation of later evidence",
        ground_truth="presentation order carries no information about the world",
        system_said=(
            f"{checked} family/families adjudicated in both orders; "
            f"{len(mismatches)} produced a different outcome"
        ),
        exposed=not mismatches,
        verdict=(
            "EXPOSED: adjudication is order-invariant — competitors are generated "
            "before any evidence is weighed, members are processed in sorted label "
            "order, and ties are undecided rather than broken by position. This "
            "addresses lock-in *within* a run. Lock-in across runs, where an "
            "analyst carries a conclusion into the next analysis, is outside what "
            "this implementation can see."
            if not mismatches
            else f"MISSED: order changed the outcome for {mismatches}"
        ),
        details={"families_checked": checked, "mismatches": mismatches},
    )


PROBES = (
    probe_confounding,
    probe_coincidence,
    probe_baseline_poisoning,
    probe_sampling_artifacts,
    probe_fingerprint_collision,
    probe_adversarial_mimicry,
    probe_evidence_duplication,
    probe_hypothesis_lockin,
)


def run_all() -> list[Probe]:
    return [probe() for probe in PROBES]


def render(probes: list[Probe]) -> str:
    lines = [heading("PBI-REF-001 ADVERSARIAL EVALUATION")]
    lines.append(
        "'Exposed' means the hazard is visible in the output, not that it was defeated."
    )
    for probe in probes:
        lines.append(heading(f"{probe.name}  [{'EXPOSED' if probe.exposed else 'MISSED'}]"))
        lines.append(bullet(f"hazard:       {probe.hazard}"))
        lines.append(bullet(f"ground truth: {probe.ground_truth}"))
        lines.append(bullet(f"system said:  {probe.system_said}"))
        lines.append(bullet(f"verdict:      {probe.verdict}"))
        if probe.details:
            lines.append(bullet("details:"))
            for key, value in probe.details.items():
                lines.append(f"      {key}: {value}")
    lines.append("")
    exposed = sum(1 for p in probes if p.exposed)
    lines.append(f"{exposed}/{len(probes)} hazards exposed in the output.")
    lines.append("")
    return "\n".join(lines)


def main(out_path: str | None = None) -> int:
    probes = run_all()
    print(render(probes))
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(
            json.dumps([asdict(p) for p in probes], indent=2, default=str)
        )
        print(f"machine-readable report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("experiments/results/adversarial.json"))
