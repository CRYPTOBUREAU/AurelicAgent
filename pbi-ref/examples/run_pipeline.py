"""Worked example: raw observations to PBI assessment, one stage at a time.

Run from the repository root::

    python examples/run_pipeline.py

Prints the pipeline stage by stage so that each artifact type can be seen in
the order the epistemic ladder is climbed, then the assessment, then the
evidentiary chain behind one hypothesis.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pbi import pipeline as pipeline_mod  # noqa: E402
from pbi.assessment import render_text, why_hypothesis  # noqa: E402
from pbi.models import PatternType, Sensor, Target  # noqa: E402
from pbi.provenance import ArtifactStore, ProvenanceGraph, render_tree  # noqa: E402
from pbi.synthetic import scenario_regime_sequence  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> int:
    # ---- the world -------------------------------------------------------
    world = scenario_regime_sequence()
    rule("0. SYNTHETIC WORLD")
    print(f"  {len(world.records)} raw records generated")
    print("  hidden ground truth exists but is NOT passed to the pipeline:")
    for span in world.ground_truth.spans:
        print(f"    [{span.start:>6.0f}, {span.end:>6.0f}]  {span.label}  {span.mechanism}")

    target = Target(id="target-alpha", name="target-alpha")
    sensor = Sensor(
        id="sensor-1",
        name="sensor-1",
        modality="rpc-log",
        channels=["latency"],
        known_limitations=["records only completed requests"],
    )
    store = ArtifactStore(":memory:", run_id="example")

    # ---- the pipeline ----------------------------------------------------
    result = pipeline_mod.run(store, world.records, target, {sensor.id: sensor})

    rule("1. OBSERVATIONS (O0)")
    print(f"  {result.ingest_report.summary()}")
    for observation in result.observations[:3]:
        print(
            f"    {observation.id[:20]}  t={observation.timestamp:>8.1f}  "
            f"{observation.channel}={observation.value:.2f}"
        )
    print(f"    ... {len(result.observations)} in total")

    rule("2. FEATURES (O0D)")
    print(f"  {len(result.bundle.features)} features over {len(result.bundle.windows)} windows")
    for name in ("event_rate", "iei_cv", "value_mean", "value_entropy_bits"):
        series = result.bundle.get(result.primary_channel, name)
        if series is None:
            continue
        values = [f"{f.value:.3g}" if f.value is not None else "-" for f in series.features[:6]]
        print(f"    {name:<22} {', '.join(values)} ...")

    rule("3. BASELINES (O0D)")
    for baseline in result.baselines:
        print(
            f"    {baseline.feature_name:<22} expected={baseline.expected:.4g}  "
            f"tolerance=[{baseline.tolerance_low:.4g}, {baseline.tolerance_high:.4g}]  "
            f"contaminated={baseline.contamination.suspected_contaminated}"
        )

    rule("4. PATTERNS (O1)")
    by_type: dict[str, int] = {}
    for pattern in result.patterns:
        by_type[pattern.pattern_type.value] = by_type.get(pattern.pattern_type.value, 0) + 1
    for pattern_type, count in sorted(by_type.items()):
        print(f"    {pattern_type:<22} {count}")
    for pattern in result.patterns:
        if pattern.pattern_type is PatternType.ANOMALY:
            print(f"    example anomaly: {pattern.description}")
            print(f"      confidence {pattern.uncertainty.confidence:.3f} — {pattern.uncertainty.basis}")
            break

    rule("5. CHANGE POINTS (O1)")
    for changepoint in result.changepoints:
        print(
            f"    t={changepoint.time:>8.0f} +/-{changepoint.time_uncertainty_s:.0f}s  "
            f"{changepoint.feature_name:<20} {changepoint.direction:<9} "
            f"magnitude={changepoint.magnitude:.4g}  conf={changepoint.uncertainty.confidence:.3f}"
        )

    rule("6. STATES AND TRANSITIONS (O2 regimes, O3 states)")
    for regime in result.regimes:
        print(f"    {regime.label}: {regime.n_members} segment(s)")
    for state in result.states:
        print(
            f"    [{state.span_start:>6.0f}, {state.span_end:>6.0f}]  {state.label:<10} "
            f"conf={state.uncertainty.confidence:.3f}  "
            f"identifiability={state.identifiability.status.value}"
        )
        if state.unknown:
            print(f"        {state.unknown.code.value}: {state.unknown.statement}")
    for transition in result.transitions:
        print(f"    {transition.from_label} -> {transition.to_label} at t={transition.time:.0f}")

    rule("7. HYPOTHESES AND FALSIFICATION (O4)")
    for hypothesis_set in result.hypothesis_sets:
        verdict = "DECIDED" if hypothesis_set.adjudication.decided else "NOT DECIDED"
        print(f"    {hypothesis_set.family}  [{verdict}]  margin={hypothesis_set.adjudication.margin:.3f}")
        if hypothesis_set.unknown:
            print(f"        {hypothesis_set.unknown.code.value}: {hypothesis_set.unknown.statement}")
    print()
    for evaluation in result.evaluations[:6]:
        print(f"    {evaluation.condition_id:<24} {evaluation.outcome:<14} -> {evaluation.effect_applied}")

    rule("8. FINGERPRINT")
    fingerprint = result.fingerprint
    print(f"    version {fingerprint.fingerprint_version}, coverage {fingerprint.observability.coverage_fraction:.1%}")
    print(f"    temporal:   {fingerprint.temporal_signature.model_dump(exclude={'source_feature_ids'})}")
    print(f"    anomalies:  {fingerprint.anomaly_profile.anomaly_count} findings")
    print(f"    transitions:{len(fingerprint.transition_history)}")
    for unknown in fingerprint.unknowns:
        print(f"    UNKNOWN {unknown.code.value}: {unknown.statement}")

    rule("9. PBI ASSESSMENT")
    print(render_text(result.assessment))

    rule("10. WHY DOES THIS HYPOTHESIS EXIST?")
    if result.hypotheses:
        hypothesis = sorted(result.hypotheses, key=lambda h: h.label)[0]
        print(why_hypothesis(store, hypothesis.id))

    rule("11. ONE FULL LINEAGE, OBSERVATION UPWARDS")
    graph = ProvenanceGraph(store)
    if result.changepoints:
        print(render_tree(graph.lineage_tree(result.changepoints[0].id, max_depth=4, max_children=2)))

    rule("SUMMARY")
    print(f"  {result.summary()}")
    print(f"  {store.count()} artifacts written to an append-only store")
    print(f"  assessment id: {result.assessment.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
