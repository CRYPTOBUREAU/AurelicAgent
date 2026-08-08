"""Adversarial tests: the system must survive deliberately misleading data.

Each test asserts the *documented* behavior of a probe, including the probes
where the correct behavior is to be fooled and to say so.  A test that demanded
the system defeat adversarial mimicry from passive arrival times would be
asserting something false.
"""

from __future__ import annotations

import pytest

from experiments import adversarial
from experiments.blind_eval import (
    score_calibration,
    score_changepoints,
    score_hypotheses,
    score_states,
)
from experiments.common import run_world
from pbi.synthetic import scenario_regime_sequence

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


# -- confounding ------------------------------------------------------------


def test_confounded_association_is_flagged_not_reported_as_a_relationship():
    probe = adversarial.probe_confounding()
    assert probe.exposed
    assert "CONFOUNDED" in probe.details.get("identifiability", [])
    assert max(probe.details["largest_attenuation"]) > 0.3


# -- coincidence ------------------------------------------------------------


def test_coincidence_is_detected_at_o1_and_refused_promotion_at_o2():
    probe = adversarial.probe_coincidence()
    assert probe.details["n_synchrony_patterns"] >= 1, "the hazard must be reached"
    assert (
        probe.details["n_flagged_period_proximity"]
        == probe.details["n_synchronization_relationships"]
    )
    assert probe.exposed


# -- baseline poisoning -----------------------------------------------------


def test_a_poisoned_baseline_notices_its_own_contamination():
    probe = adversarial.probe_baseline_poisoning()
    assert probe.exposed
    assert probe.details["flagged"]
    assert max(probe.details["robust_shifts"].values()) > 1.0


def test_baseline_poisoning_is_only_partially_survivable():
    """Flagging is not the same as recovering; the verdict must say so."""
    probe = adversarial.probe_baseline_poisoning()
    assert "PARTIAL" in probe.verdict


# -- sampling artifacts -----------------------------------------------------


def test_sparse_sampling_produces_no_spurious_regime_claims():
    probe = adversarial.probe_sampling_artifacts()
    assert probe.details["n_changepoints"] == 0
    assert probe.details["n_regimes"] == 0
    assert probe.details["unknown_codes"]


def test_the_coverage_estimator_admits_it_cannot_see_uniform_thinning():
    probe = adversarial.probe_sampling_artifacts()
    assert probe.details["reported_coverage"] > 0.5  # the estimator is wrong here
    assert "coverage" in probe.verdict and "would not generalise" in probe.verdict


# -- fingerprint collision and mimicry --------------------------------------


def test_fingerprint_collision_never_becomes_an_identity_claim():
    probe = adversarial.probe_fingerprint_collision()
    assert probe.exposed
    assert 0.0 <= probe.details["overall_similarity"] <= 1.0
    assert "entropy_profile" in probe.details["per_profile"]


def test_adversarial_mimicry_fools_the_fingerprint_and_is_reported_as_such():
    probe = adversarial.probe_adversarial_mimicry()
    assert probe.details["per_profile"]["temporal_signature"] > 0.9
    assert "FOOLED" in probe.verdict
    assert probe.exposed  # exposed == the causal claim was refused


# -- evidence duplication ---------------------------------------------------


def test_shared_observational_basis_is_not_counted_twice():
    probe = adversarial.probe_evidence_duplication()
    assert probe.exposed
    worst = probe.details["worst_case"]
    assert isinstance(worst, dict)
    assert worst["independent_sum"] < worst["naive_sum"]
    assert worst["n_dropped_as_redundant"] >= 1


# -- hypothesis lock-in -----------------------------------------------------


def test_adjudication_does_not_depend_on_presentation_order():
    probe = adversarial.probe_hypothesis_lockin()
    assert probe.details["families_checked"] >= 1
    assert probe.details["mismatches"] == []
    assert probe.exposed


# -- blind scoring ----------------------------------------------------------


def test_blind_evaluation_scores_a_withheld_ground_truth():
    outcome = run_world(scenario_regime_sequence(span_s=3600.0, order=("A", "B", "C")))
    changepoints = score_changepoints(outcome)
    assert changepoints.true_positives + changepoints.false_negatives == 2
    assert changepoints.recall >= 0.5

    states = score_states(outcome)
    assert states["scored"]
    assert 0.0 <= states["duration_weighted_accuracy"] <= 1.0
    assert "over_segmentation" in states

    calibration = score_calibration(outcome)
    assert calibration["scored"]
    assert 0.0 <= calibration["expected_calibration_error"] <= 1.0

    hypotheses = score_hypotheses(outcome)
    assert hypotheses["n_sets"] >= 1
    assert hypotheses["n_decided"] + hypotheses["n_undecided"] == hypotheses["n_sets"]


def test_a_symmetric_excursion_is_missed_and_the_miss_is_documented():
    """A -> B -> A defeats single-split binary segmentation.

    Asserted rather than hidden: the detector's limitations list says this
    happens, the blind evaluation reports it as a known failure, and this test
    fails loudly if the behavior ever changes without the documentation
    changing with it.
    """
    from pbi.changepoint.detector import LIMITATIONS

    outcome = run_world(scenario_regime_sequence(span_s=3600.0, order=("A", "B", "A")))
    score = score_changepoints(outcome)
    assert score.true_positives == 0
    assert score.false_negatives == 2
    assert any("symmetric excursion" in limitation for limitation in LIMITATIONS)
    # having missed the change, the system claims nothing rather than guessing
    assert not outcome.result.hypotheses


def test_the_probe_suite_runs_end_to_end():
    probes = adversarial.run_all()
    assert len(probes) == 8
    assert {p.name for p in probes} == {
        "confounding",
        "coincidence",
        "baseline_poisoning",
        "sampling_artifacts",
        "fingerprint_collision",
        "adversarial_mimicry",
        "evidence_duplication",
        "hypothesis_lockin",
    }
    for probe in probes:
        assert probe.hazard and probe.ground_truth and probe.verdict
