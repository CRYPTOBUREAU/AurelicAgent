"""``pbi`` — command line interface.

The whole pipeline is reachable without touching an internal object:

    pbi synth       generate a synthetic scenario (records + hidden truth)
    pbi ingest      records -> immutable observations
    pbi baseline    fit and print baselines for the monitored features
    pbi analyze     features -> ... -> assessment
    pbi fingerprint print a target's behavioral fingerprint
    pbi compare     compare two fingerprints
    pbi assess      print an assessment (text or JSON)
    pbi explain     reconstruct the evidentiary chain
    pbi benchmark   run the blind evaluation or the adversarial suite

``synth`` writes the records and the ground truth to *separate files*, and no
other subcommand reads the truth file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import baseline as baseline_mod
from . import fingerprint as fingerprint_mod
from . import pipeline as pipeline_mod
from . import synthetic
from .assessment import explain_assessment, render_json, render_text
from .models import BehavioralFingerprint, PBIAssessment, Sensor, Target
from .provenance import ArtifactStore


def _load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _entities(records: list[dict[str, Any]]) -> tuple[Target, dict[str, Sensor]]:
    """Declare the target and sensors named by a record set.

    Entity ids are analyst declarations.  When an id is supplied it is used
    verbatim so that a data file and a store agree; when omitted, ``Entity``
    derives a content-addressed one.
    """
    target_ids = sorted({str(r["target_id"]) for r in records})
    target = Target(id=target_ids[0], name=target_ids[0])
    sensors: dict[str, Sensor] = {}
    for sensor_id in sorted({str(r["sensor_id"]) for r in records}):
        channels = sorted({str(r["channel"]) for r in records if str(r["sensor_id"]) == sensor_id})
        sensors[sensor_id] = Sensor(
            id=sensor_id, name=sensor_id, modality="synthetic-log", channels=channels
        )
    return target, sensors


def _resolve_target(store: ArtifactStore, requested: str | None) -> Target:
    targets = store.targets()
    if requested:
        for target in targets:
            if target.id == requested or target.name == requested:
                return target
        raise SystemExit(f"no declared target matches {requested!r}")
    if not targets:
        raise SystemExit("no target has been declared in this store; run `pbi ingest` first")
    if len(targets) > 1:
        names = ", ".join(t.id for t in targets)
        raise SystemExit(f"several targets in this store; choose one with --target: {names}")
    return targets[0]


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------


def cmd_synth(args: argparse.Namespace) -> int:
    if args.scenario not in synthetic.SCENARIOS:
        raise SystemExit(
            f"unknown scenario {args.scenario!r}; available: "
            + ", ".join(sorted(synthetic.SCENARIOS))
        )
    world = synthetic.SCENARIOS[args.scenario](seed=args.seed)
    out = Path(args.out)
    records_path = out / f"{args.scenario}.records.jsonl"
    truth_path = out / f"{args.scenario}.truth.json"
    _write_records(records_path, world.records)
    truth_path.write_text(
        world.ground_truth.model_dump_json(indent=2) if world.ground_truth else "{}"
    )
    print(f"records      {records_path}  ({len(world.records)} records)")
    print(f"ground truth {truth_path}  (never read by the analysis path)")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    records = _load_records(Path(args.records))
    target, sensors = _entities(records)
    store = ArtifactStore(args.db)
    report = pipeline_mod.ingest_stage(store, records, target, sensors)
    print(report.summary())
    for rejection in report.rejected[:10]:
        print(f"  rejected: {rejection.detail}")
    print(f"target {target.id}; store now holds {store.count()} artifacts")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    target = _resolve_target(store, args.target)
    observations = store.analysis_observations(target.id)
    if not observations:
        raise SystemExit("no observations for this target")

    from . import features as features_mod

    config = pipeline_mod.PipelineConfig()
    bundle = features_mod.extract(store, observations, target.id, config.features)
    printed = 0
    for channel in bundle.channels():
        for name in config.monitored_features:
            series = bundle.get(channel, name)
            if series is None:
                continue
            fitted = baseline_mod.fit_historical(
                store, series, config.baseline_fit_fraction, config.baseline
            )
            if fitted is None:
                continue
            printed += 1
            print(f"{fitted.baseline_kind.value} {channel}:{name}  {fitted.id}")
            print(
                f"    expected={fitted.expected}  tolerance="
                f"[{fitted.tolerance_low}, {fitted.tolerance_high}]"
            )
            print(f"    rule: {fitted.tolerance_rule}")
            print(
                f"    contamination: suspected={fitted.contamination.suspected_contaminated} "
                f"suspect_fraction={fitted.contamination.suspect_fraction:.3f} "
                f"robust_shift={fitted.contamination.robust_vs_classical_shift:.3f}"
            )
            for note in fitted.contamination.notes:
                print(f"      - {note}")
    print(f"{printed} baseline(s) fitted")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    target = _resolve_target(store, args.target)
    observations = store.analysis_observations(target.id)
    result = pipeline_mod.analyze(store, observations, target, store.sensors())
    print(result.summary())
    if result.assessment is not None:
        print(f"assessment {result.assessment.id}")
    if result.fingerprint is not None:
        print(f"fingerprint {result.fingerprint.id}")
    for unknown in result.unknowns:
        print(f"UNKNOWN {unknown.code.value}: {unknown.statement}")
    return 0


def _latest(store: ArtifactStore, kind: type, target_id: str | None = None):
    items = store.of_kind(kind, target_id=target_id)
    if not items:
        return None
    return sorted(items, key=lambda a: (a.created_at, a.id))[-1]


def cmd_fingerprint(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    target = _resolve_target(store, args.target)
    fingerprint = _latest(store, BehavioralFingerprint, target.id)
    if fingerprint is None:
        raise SystemExit("no fingerprint in this store; run `pbi analyze` first")
    print(fingerprint.model_dump_json(indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    left = store.get(args.left)
    right = store.get(args.right)
    assert isinstance(left, BehavioralFingerprint) and isinstance(right, BehavioralFingerprint)
    comparison = fingerprint_mod.compare(store, left, right)
    print(f"overall similarity  {comparison.overall_similarity:.4f}")
    print(f"divergence          {comparison.divergence:.4f}")
    for profile in comparison.profiles:
        state = "" if profile.comparable else "  (not comparable)"
        print(f"  {profile.profile:<24} {profile.similarity:.4f}{state}")
        for note in profile.distinct_features[:3]:
            print(f"      differs: {note}")
    for limitation in comparison.observability_limitations:
        print(f"  limitation: {limitation}")
    print()
    print(f"causal_claim={comparison.causal_claim}  identity_claim={comparison.identity_claim}")
    print(comparison.interpretation_caveat)
    return 0


def cmd_assess(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    if args.assessment:
        assessment = store.get(args.assessment)
    else:
        target = _resolve_target(store, args.target)
        assessment = _latest(store, PBIAssessment, target.id)
    if assessment is None:
        raise SystemExit("no assessment in this store; run `pbi analyze` first")
    assert isinstance(assessment, PBIAssessment)
    print(render_json(assessment) if args.json else render_text(assessment))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.db)
    artifact_id = args.id
    if artifact_id is None:
        target = _resolve_target(store, args.target)
        assessment = _latest(store, PBIAssessment, target.id)
        if assessment is None:
            raise SystemExit("no assessment in this store; run `pbi analyze` first")
        artifact_id = assessment.id
    print(explain_assessment(store, artifact_id, args.depth, args.breadth))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    if args.suite == "blind":
        from experiments.blind_eval import main as blind_main

        return blind_main()
    from experiments.adversarial import main as adversarial_main

    return adversarial_main()


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pbi", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="generate a synthetic scenario")
    p.add_argument("--scenario", default="regime_sequence")
    p.add_argument("--out", default="datasets/synthetic")
    p.add_argument("--seed", type=int, default=synthetic.DEFAULT_SEED)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("ingest", help="records -> immutable observations")
    p.add_argument("--db", required=True)
    p.add_argument("--records", required=True)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("baseline", help="fit and print baselines")
    p.add_argument("--db", required=True)
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("analyze", help="run the analytical pipeline")
    p.add_argument("--db", required=True)
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("fingerprint", help="print a behavioral fingerprint")
    p.add_argument("--db", required=True)
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_fingerprint)

    p = sub.add_parser("compare", help="compare two fingerprints")
    p.add_argument("--db", required=True)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("assess", help="print an assessment")
    p.add_argument("--db", required=True)
    p.add_argument("--target", default=None)
    p.add_argument("--assessment", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_assess)

    p = sub.add_parser("explain", help="reconstruct the evidentiary chain")
    p.add_argument("--db", required=True)
    p.add_argument("--target", default=None)
    p.add_argument("--id", default=None, help="artifact id; defaults to the latest assessment")
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--breadth", type=int, default=3)
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("benchmark", help="run an evaluation suite")
    p.add_argument("--suite", choices=("blind", "adversarial"), default="blind")
    p.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
