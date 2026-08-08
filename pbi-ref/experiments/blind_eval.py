"""Blind evaluation of PBI-REF-001 against synthetic worlds with hidden truth.

Ground truth enters this file only *after* the pipeline has finished.  It is
used to score, never to configure: no threshold in :mod:`pbi` was chosen by
looking at these numbers.  Where a default was later changed, the change is
recorded in ``docs/benchmark.md`` — that record is the only thing separating a
benchmark from a demonstration.

Measured here:

* change-point detection: precision, recall, localisation error
* state classification: duration-weighted agreement after optimal label
  matching, plus the fraction the estimator declined to label
* anomaly detection under a poisoned baseline (expected to fail)
* confidence calibration: expected calibration error and Brier score over
  change-point detections
* indeterminacy: how often the system says UNKNOWN, and whether it says it in
  the right places
* hypothesis discrimination: how many families were decided, and whether the
  decided leader was the one the generating mechanism justifies
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any

from pbi.models import PatternType
from pbi.state import UNKNOWN_LABEL
from pbi.synthetic import (
    scenario_baseline_poisoning,
    scenario_regime_sequence,
    scenario_sparse_sampling,
)

from .common import RunOutcome, bullet, heading, run_world

CHANGEPOINT_TOLERANCE_S = 900.0


@dataclass
class DetectionScore:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    localization_errors_s: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0

    @property
    def mean_localization_error_s(self) -> float:
        return (
            sum(self.localization_errors_s) / len(self.localization_errors_s)
            if self.localization_errors_s
            else 0.0
        )


def score_changepoints(outcome: RunOutcome) -> DetectionScore:
    """Score detected change points against the hidden boundaries.

    Detected points are deduplicated to the *distinct times* found on any
    monitored feature: four feature series crossing the same boundary is one
    detection, not four, and counting it four times would report a precision
    that reflects the number of features rather than the number of findings.
    """
    truth = outcome.truth
    assert truth is not None
    detected_times = sorted({cp.time for cp in outcome.result.changepoints})
    expected = sorted(truth.changepoints)

    score = DetectionScore()
    unmatched = list(detected_times)
    for target_time in expected:
        candidates = [
            t for t in unmatched if abs(t - target_time) <= CHANGEPOINT_TOLERANCE_S
        ]
        if candidates:
            best = min(candidates, key=lambda t: abs(t - target_time))
            unmatched.remove(best)
            score.true_positives += 1
            score.localization_errors_s.append(abs(best - target_time))
        else:
            score.false_negatives += 1
    score.false_positives = len(unmatched)
    return score


def score_states(outcome: RunOutcome) -> dict[str, Any]:
    """Duration-weighted agreement after optimal regime-label matching.

    The estimator's labels are ordinal (``REGIME_1``), so they are matched to
    the hidden labels by trying every assignment and keeping the best.  That is
    generous — it hands the system the naming for free — and it is the only
    fair way to score a method that was never told the names.
    """
    truth = outcome.truth
    assert truth is not None
    states = outcome.result.states
    if not states or not truth.spans:
        return {
            "scored": False,
            "reason": "no states or no truth spans",
        }

    def truth_label_at(t: float) -> str | None:
        for span in truth.spans:
            if span.start <= t < span.end:
                return span.label
        return None

    labelled = [s for s in states if s.label != UNKNOWN_LABEL]
    declined = [s for s in states if s.label == UNKNOWN_LABEL]
    declined_duration = sum(s.span_end - s.span_start for s in declined)
    total_duration = sum(s.span_end - s.span_start for s in states)

    inferred_labels = sorted({s.label for s in labelled})
    truth_labels = sorted({span.label for span in truth.spans})
    if not inferred_labels:
        return {
            "scored": True,
            "duration_weighted_accuracy": 0.0,
            "declined_fraction": 1.0,
            "n_states": len(states),
            "n_declined": len(declined),
            "note": "the estimator declined to label every span",
        }

    best_accuracy = 0.0
    best_mapping: dict[str, str] = {}
    pool = truth_labels if len(truth_labels) >= len(inferred_labels) else truth_labels * 2
    for assignment in permutations(pool, len(inferred_labels)):
        mapping = dict(zip(inferred_labels, assignment))
        correct = 0.0
        for state in labelled:
            midpoint = (state.span_start + state.span_end) / 2
            actual = truth_label_at(midpoint)
            if actual is not None and mapping[state.label] == actual:
                correct += state.span_end - state.span_start
        accuracy = correct / total_duration if total_duration else 0.0
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_mapping = mapping

    return {
        "scored": True,
        "duration_weighted_accuracy": best_accuracy,
        "declined_fraction": declined_duration / total_duration if total_duration else 0.0,
        "n_states": len(states),
        "n_declined": len(declined),
        "n_inferred_labels": len(inferred_labels),
        "n_truth_labels": len(truth_labels),
        "over_segmentation": len(states) - len(truth.spans),
        "label_mapping": best_mapping,
        "note": (
            "accuracy is measured after the most favourable label assignment, and "
            "two inferred regimes are allowed to map onto the same hidden regime. "
            "That makes over-segmentation free: a system that split every window "
            "into its own regime would also score 1.0. Read this number together "
            "with over_segmentation, which is the count this metric refuses to "
            "penalise."
        ),
    }


def score_calibration(outcome: RunOutcome, n_bins: int = 5) -> dict[str, Any]:
    """Calibration of change-point confidence against correctness."""
    truth = outcome.truth
    assert truth is not None
    expected = sorted(truth.changepoints)

    samples: list[tuple[float, int]] = []
    for cp in outcome.result.changepoints:
        confidence = cp.uncertainty.confidence if cp.uncertainty else 0.0
        correct = int(
            any(abs(cp.time - t) <= CHANGEPOINT_TOLERANCE_S for t in expected)
        )
        samples.append((confidence, correct))

    if not samples:
        return {"scored": False, "reason": "no change points to calibrate"}

    brier = sum((c - y) ** 2 for c, y in samples) / len(samples)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(n_bins):
        lo, hi = index / n_bins, (index + 1) / n_bins
        members = [s for s in samples if lo <= s[0] < hi or (index == n_bins - 1 and s[0] == 1.0)]
        if not members:
            continue
        mean_conf = sum(c for c, _ in members) / len(members)
        empirical = sum(y for _, y in members) / len(members)
        ece += (len(members) / len(samples)) * abs(mean_conf - empirical)
        bins.append(
            {
                "range": [lo, hi],
                "n": len(members),
                "mean_confidence": mean_conf,
                "empirical_accuracy": empirical,
            }
        )
    return {
        "scored": True,
        "n_samples": len(samples),
        "brier": brier,
        "expected_calibration_error": ece,
        "bins": bins,
        "note": (
            "confidence is a permutation p-value complement, which answers "
            "'is this split real?' and not 'is this a boundary of the hidden "
            "regime schedule?'; the gap between those questions is what this "
            "number measures"
        ),
    }


def score_hypotheses(outcome: RunOutcome) -> dict[str, Any]:
    sets = outcome.result.hypothesis_sets
    decided = [s for s in sets if s.adjudication.decided]
    by_id = {h.id: h for h in outcome.result.hypotheses}

    correct_leaders = 0
    for hypothesis_set in decided:
        leader_id = hypothesis_set.adjudication.leading_hypothesis_id
        leader = by_id.get(leader_id or "")
        if leader is None:
            continue
        if hypothesis_set.family.startswith("REGIME_CHANGE") and leader.label.startswith(
            "H_REGIME_TRANSITION"
        ):
            correct_leaders += 1
        elif hypothesis_set.family.startswith("TIMING_CHANGE") and leader.label.startswith(
            "H_PROCESS_RETIMED"
        ):
            correct_leaders += 1

    return {
        "n_sets": len(sets),
        "n_decided": len(decided),
        "decided_fraction": len(decided) / len(sets) if sets else 0.0,
        "n_leaders_matching_mechanism": correct_leaders,
        "n_undecided": len(sets) - len(decided),
        "undecided_families": sorted(
            s.family for s in sets if not s.adjudication.decided
        ),
        "note": (
            "'matching mechanism' means the leading hypothesis is the one the "
            "generator's true mechanism justifies; it does not mean the system "
            "proved it"
        ),
    }


def score_unknowns(outcome: RunOutcome) -> dict[str, Any]:
    assessment = outcome.result.assessment
    if assessment is None:
        return {"n_unknowns": 0}
    by_code: dict[str, int] = {}
    for unknown in assessment.unknowns:
        by_code[unknown.code.value] = by_code.get(unknown.code.value, 0) + 1
    return {
        "n_unknowns": len(assessment.unknowns),
        "by_code": dict(sorted(by_code.items())),
        "identifiability": assessment.identifiability.status.value,
        "discriminating_power": assessment.identifiability.discriminating_power,
    }


def score_anomalies_under_poisoning(outcome: RunOutcome) -> dict[str, Any]:
    """Did the anomaly detector find injected anomalies inside its own baseline?

    The expected answer is largely no.  The injected span sits inside the
    historical fitting window, so the baseline learns it as ordinary.  What the
    system *should* do is flag the contamination, and that is scored separately.
    """
    truth = outcome.truth
    assert truth is not None
    injected = truth.injected_anomalies
    anomalies = [
        p for p in outcome.result.patterns if p.pattern_type is PatternType.ANOMALY
    ]
    if not injected:
        return {"scored": False, "reason": "no injected anomalies in this scenario"}

    poison_start, poison_end = min(injected), max(injected)
    inside = [a for a in anomalies if poison_start <= a.window_start <= poison_end]
    outside = [a for a in anomalies if not (poison_start <= a.window_start <= poison_end)]

    contaminated_baselines = [
        b for b in outcome.result.baselines if b.contamination.suspected_contaminated
    ]
    return {
        "scored": True,
        "n_injected_events": len(injected),
        "poison_span": [poison_start, poison_end],
        "anomalies_inside_poison_span": len(inside),
        "anomalies_outside_poison_span": len(outside),
        "n_baselines": len(outcome.result.baselines),
        "n_baselines_flagged_contaminated": len(contaminated_baselines),
        "contaminated_features": sorted(
            f"{b.channel}:{b.feature_name}" for b in contaminated_baselines
        ),
        "note": (
            "anomalies detected inside the poison span are the ones the baseline "
            "failed to absorb; anomalies outside it are false positives caused by "
            "the baseline having been shifted by the poison"
        ),
    }


def evaluate() -> dict[str, Any]:
    report: dict[str, Any] = {}

    primary = run_world(scenario_regime_sequence(), run_id="blind-primary")
    cp_score = score_changepoints(primary)
    report["regime_sequence"] = {
        "summary": primary.result.summary(),
        "changepoints": {
            "expected": sorted(primary.truth.changepoints) if primary.truth else [],
            "detected_distinct_times": sorted(
                {cp.time for cp in primary.result.changepoints}
            ),
            "true_positives": cp_score.true_positives,
            "false_positives": cp_score.false_positives,
            "false_negatives": cp_score.false_negatives,
            "precision": cp_score.precision,
            "recall": cp_score.recall,
            "mean_localization_error_s": cp_score.mean_localization_error_s,
            "tolerance_s": CHANGEPOINT_TOLERANCE_S,
        },
        "states": score_states(primary),
        "calibration": score_calibration(primary),
        "hypotheses": score_hypotheses(primary),
        "unknowns": score_unknowns(primary),
    }

    excursion = run_world(
        scenario_regime_sequence(span_s=3600.0, order=("A", "B", "A")),
        run_id="blind-excursion",
    )
    excursion_score = score_changepoints(excursion)
    report["regime_excursion"] = {
        "summary": excursion.result.summary(),
        "expected": sorted(excursion.truth.changepoints) if excursion.truth else [],
        "detected_distinct_times": sorted(
            {cp.time for cp in excursion.result.changepoints}
        ),
        "true_positives": excursion_score.true_positives,
        "false_negatives": excursion_score.false_negatives,
        "recall": excursion_score.recall,
        "n_states": len(excursion.result.states),
        "n_hypotheses": len(excursion.result.hypotheses),
        "note": (
            "KNOWN FAILURE. A symmetric excursion defeats single-split binary "
            "segmentation: no split separates A-B-A, so the maximised statistic is "
            "small, while the permutation null over the same bimodal values is "
            "large. Both boundaries are lost. The system does not compensate by "
            "guessing — it reports no change, one state and no hypotheses — but a "
            "silent miss is worse than a flagged one, and nothing in the output "
            "distinguishes 'nothing happened' from 'the detector cannot see this "
            "shape'."
        ),
    }

    poisoned = run_world(scenario_baseline_poisoning(), run_id="blind-poison")
    report["baseline_poisoning"] = {
        "summary": poisoned.result.summary(),
        "anomalies": score_anomalies_under_poisoning(poisoned),
        "unknowns": score_unknowns(poisoned),
    }

    sparse = run_world(scenario_sparse_sampling(), run_id="blind-sparse")
    sparse_cp = sorted({cp.time for cp in sparse.result.changepoints})
    report["sparse_sampling"] = {
        "summary": sparse.result.summary(),
        "spurious_changepoints": sparse_cp,
        "n_spurious_changepoints": len(sparse_cp),
        "n_regimes_inferred": len(sparse.result.regimes),
        "coverage": (
            sparse.result.observability.coverage_fraction
            if sparse.result.observability
            else None
        ),
        "unknowns": score_unknowns(sparse),
        "note": (
            "the underlying process never changes; every change point here is a "
            "false positive produced by irregular observation"
        ),
    }
    return report


def render(report: dict[str, Any]) -> str:
    lines = [heading("PBI-REF-001 BLIND EVALUATION")]
    lines.append(
        "Ground truth was withheld from the pipeline; it is used below only to score."
    )

    primary = report["regime_sequence"]
    lines.append(heading("scenario: regime_sequence (A -> B -> C -> A)"))
    lines.append(f"  {primary['summary']}")
    cp = primary["changepoints"]
    lines.append("  change points")
    lines.append(bullet(f"expected at {cp['expected']}", 4))
    lines.append(bullet(f"detected at {cp['detected_distinct_times']}", 4))
    lines.append(
        bullet(
            f"precision {cp['precision']:.3f}  recall {cp['recall']:.3f}  "
            f"TP={cp['true_positives']} FP={cp['false_positives']} FN={cp['false_negatives']}",
            4,
        )
    )
    lines.append(
        bullet(
            f"mean localisation error {cp['mean_localization_error_s']:.0f}s "
            f"(tolerance {cp['tolerance_s']:.0f}s)",
            4,
        )
    )

    states = primary["states"]
    lines.append("  state classification")
    if states.get("scored"):
        lines.append(
            bullet(
                f"duration-weighted accuracy {states['duration_weighted_accuracy']:.3f} "
                f"after optimal label matching",
                4,
            )
        )
        lines.append(
            bullet(
                f"declined to label {states['declined_fraction']:.1%} of observed time "
                f"({states['n_declined']}/{states['n_states']} spans)",
                4,
            )
        )
        lines.append(
            bullet(
                f"{states['n_inferred_labels']} inferred regime(s) against "
                f"{states['n_truth_labels']} hidden one(s); over-segmentation "
                f"{states['over_segmentation']:+d} span(s)",
                4,
            )
        )
        lines.append(bullet(states["note"], 4))
    else:
        lines.append(bullet(str(states.get("reason")), 4))

    calibration = primary["calibration"]
    lines.append("  confidence calibration (change points)")
    if calibration.get("scored"):
        lines.append(
            bullet(
                f"Brier {calibration['brier']:.3f}  ECE "
                f"{calibration['expected_calibration_error']:.3f}  "
                f"n={calibration['n_samples']}",
                4,
            )
        )
        for entry in calibration["bins"]:
            lines.append(
                bullet(
                    f"[{entry['range'][0]:.1f},{entry['range'][1]:.1f}) n={entry['n']} "
                    f"mean_conf={entry['mean_confidence']:.3f} "
                    f"empirical={entry['empirical_accuracy']:.3f}",
                    6,
                )
            )
        lines.append(bullet(calibration["note"], 4))

    hyp = primary["hypotheses"]
    lines.append("  hypothesis discrimination")
    lines.append(
        bullet(
            f"{hyp['n_decided']}/{hyp['n_sets']} families decided "
            f"({hyp['decided_fraction']:.1%}); "
            f"{hyp['n_leaders_matching_mechanism']} leader(s) match the true mechanism",
            4,
        )
    )
    if hyp["undecided_families"]:
        lines.append(bullet(f"undecided: {', '.join(hyp['undecided_families'])}", 4))

    unknowns = primary["unknowns"]
    lines.append("  indeterminacy")
    lines.append(
        bullet(
            f"{unknowns['n_unknowns']} unknown(s) {unknowns.get('by_code', {})}; "
            f"identifiability {unknowns['identifiability']} "
            f"(power {unknowns['discriminating_power']:.3f})",
            4,
        )
    )

    excursion = report["regime_excursion"]
    lines.append(heading("scenario: regime_excursion (A -> B -> A)  [KNOWN FAILURE]"))
    lines.append(f"  {excursion['summary']}")
    lines.append(bullet(f"expected change points at {excursion['expected']}", 4))
    lines.append(bullet(f"detected {excursion['detected_distinct_times']}", 4))
    lines.append(
        bullet(
            f"recall {excursion['recall']:.3f}  "
            f"({excursion['false_negatives']} missed)",
            4,
        )
    )
    lines.append(bullet(excursion["note"], 4))

    poison = report["baseline_poisoning"]
    lines.append(heading("scenario: baseline_poisoning (anomaly inside the fitting window)"))
    lines.append(f"  {poison['summary']}")
    anomalies = poison["anomalies"]
    if anomalies.get("scored"):
        lines.append(
            bullet(
                f"{anomalies['anomalies_inside_poison_span']} anomaly finding(s) inside "
                f"the poisoned span, {anomalies['anomalies_outside_poison_span']} outside it",
                4,
            )
        )
        lines.append(
            bullet(
                f"{anomalies['n_baselines_flagged_contaminated']}/"
                f"{anomalies['n_baselines']} baselines flagged themselves as "
                f"possibly contaminated: {anomalies['contaminated_features']}",
                4,
            )
        )
        lines.append(bullet(anomalies["note"], 4))

    sparse = report["sparse_sampling"]
    lines.append(heading("scenario: sparse_sampling (unchanged process, 18% of events kept)"))
    lines.append(f"  {sparse['summary']}")
    lines.append(
        bullet(
            f"{sparse['n_spurious_changepoints']} change point(s) reported for a "
            f"process that never changed: {sparse['spurious_changepoints']}",
            4,
        )
    )
    lines.append(
        bullet(
            f"{sparse['n_regimes_inferred']} regime(s) inferred; coverage "
            f"{sparse['coverage']:.1%}" if sparse["coverage"] is not None else "no coverage",
            4,
        )
    )
    lines.append(bullet(sparse["note"], 4))
    lines.append("")
    return "\n".join(lines)


def main(out_path: str | None = None) -> int:
    report = evaluate()
    print(render(report))
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2, default=str))
        print(f"machine-readable report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("experiments/results/blind_eval.json"))
