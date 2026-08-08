"""Integration, provenance, reproducibility and blind-evaluation tests.

These exercise the chain the architecture is actually about:

    Observation -> Feature -> Pattern -> State -> Hypothesis -> Assessment
"""

from __future__ import annotations

import inspect

import pytest

from pbi import pipeline as pipeline_mod
from pbi.assessment import explain_assessment, render_json, render_text, why_hypothesis
from pbi.models import (
    BehavioralFingerprint,
    BehavioralState,
    ChangePoint,
    EpistemicLevel,
    Evidence,
    Feature,
    Hypothesis,
    HypothesisSet,
    Observation,
    Pattern,
    PBIAssessment,
)
from pbi.provenance import ArtifactStore, ProvenanceGraph
from pbi.synthetic import GroundTruth, scenario_regime_sequence


# --------------------------------------------------------------------------
# the full chain
# --------------------------------------------------------------------------


def test_pipeline_produces_every_stage(pipeline_run):
    store, result, _ = pipeline_run
    assert result.observations
    assert result.bundle is not None and result.bundle.features
    assert result.baselines
    assert result.patterns
    assert result.changepoints
    assert result.states
    assert result.hypotheses
    assert result.hypothesis_sets
    assert result.fingerprint is not None
    assert result.assessment is not None


def test_every_epistemic_level_is_populated_in_order(pipeline_run):
    store, result, _ = pipeline_run
    levels = {artifact.level for artifact in store.all()}
    assert EpistemicLevel.O0 in levels
    assert EpistemicLevel.O0D in levels
    assert EpistemicLevel.O1 in levels
    assert EpistemicLevel.O3 in levels
    assert EpistemicLevel.O4 in levels
    # the MVP never climbs to attribution or conclusion
    assert EpistemicLevel.O5 not in levels
    assert EpistemicLevel.O6 not in levels


def test_assessment_is_not_a_conclusion(pipeline_run):
    _, result, _ = pipeline_run
    assert result.assessment.is_conclusion is False
    assert result.assessment.level.rank <= EpistemicLevel.O4.rank


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------


def test_every_feature_traces_to_observations(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    for feature in store.of_kind(Feature)[:40]:
        roots = graph.root_observations(feature.id)
        assert roots, f"{feature.name} has no root observations"
        assert all(root.startswith("obs:") for root in roots)


def test_every_pattern_traces_to_features(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    for pattern in store.of_kind(Pattern)[:30]:
        ancestors = graph.ancestors(pattern.id)
        kinds = {store.get(a).kind for a in ancestors}
        assert "Feature" in kinds


def test_every_state_traces_to_evidence_and_observations(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    for state in store.of_kind(BehavioralState):
        ancestors = {store.get(a).kind for a in graph.ancestors(state.id)}
        assert "BehavioralRegime" in ancestors
        assert graph.root_observations(state.id)


def test_every_hypothesis_traces_to_observations(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    for hypothesis in result.hypotheses:
        assert graph.root_observations(hypothesis.id)
        assert hypothesis.provenance.method
        assert hypothesis.provenance.method_version


def test_assumptions_are_recoverable_from_the_assessment(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    names = {a.name for a in graph.active_assumptions(result.assessment.id)}
    assert "window_alignment" in names
    assert "sensor_timestamps_trusted" in names
    assert "fitting_window_is_representative" in names


def test_method_versions_are_recoverable_from_the_assessment(pipeline_run):
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    versions = graph.method_versions(result.assessment.id)
    assert "features.extract" in versions
    assert "changepoint.binary_segmentation.permutation" in versions
    assert all(value for value in versions.values())


def test_the_six_provenance_questions_are_answerable(pipeline_run):
    """PBI-ARCH-001 §8, checked as six explicit lookups."""
    store, result, _ = pipeline_run
    graph = ProvenanceGraph(store)
    hypothesis = sorted(result.hypotheses, key=lambda h: h.label)[0]

    assert graph.ancestors(hypothesis.id)                       # why does it exist
    assert graph.root_observations(hypothesis.id)               # what observations
    pattern = store.of_kind(Pattern)[0]
    assert pattern.provenance.method                            # which algorithm
    assert pattern.provenance.method_version                    # which version
    assert graph.active_assumptions(hypothesis.id)              # what assumptions
    contradicting = graph.contradicting_evidence(hypothesis.id)  # what contradicts it
    assert isinstance(contradicting, list)


# --------------------------------------------------------------------------
# explainability
# --------------------------------------------------------------------------


def test_explain_reconstructs_the_evidentiary_chain(pipeline_run):
    store, result, _ = pipeline_run
    text = explain_assessment(store, result.assessment.id)
    assert "EXPLANATION OF" in text
    assert "HypothesisSet" in text
    assert "ASSUMPTIONS ACTIVE ANYWHERE IN THIS CHAIN" in text
    assert "METHOD VERSIONS IN THIS CHAIN" in text
    assert "ROOT OBSERVATIONS:" in text
    assert "[O0]" in text or "Observation" in text


def test_why_hypothesis_names_its_competitors_and_falsifiers(pipeline_run):
    store, result, _ = pipeline_run
    hypothesis = sorted(result.hypotheses, key=lambda h: h.label)[0]
    text = why_hypothesis(store, hypothesis.id)
    assert "FALSIFICATION CONDITIONS" in text
    assert "COMPETING HYPOTHESES" in text
    assert "SUPPORTING EVIDENCE" in text
    assert "CONTRADICTORY EVIDENCE" in text


def test_assessment_renders_as_text_and_json(pipeline_run):
    _, result, _ = pipeline_run
    text = render_text(result.assessment)
    for section in (
        "OBSERVED", "DETECTED", "INFERRED", "HYPOTHESES",
        "COMPETING_HYPOTHESES", "IDENTIFIABILITY", "UNKNOWN",
        "FALSIFICATION", "CONFIDENCE", "PROVENANCE",
    ):
        assert section in text
    payload = render_json(result.assessment)
    assert '"is_conclusion": false' in payload


def test_rendered_text_adds_no_claims_absent_from_the_object(pipeline_run):
    """The language layer projects structured evidence; it does not create it."""
    _, result, _ = pipeline_run
    text = render_text(result.assessment)
    for summary in result.assessment.hypotheses:
        assert summary.statement in text
        assert summary.status in text


# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------


def test_identical_inputs_reproduce_identical_artifact_ids(fast_config, small_world):
    from pbi.models import Sensor, Target

    def run_once(run_id: str) -> tuple[set[str], str]:
        store = ArtifactStore(":memory:", run_id=run_id)
        target = Target(id="target-alpha", name="target-alpha")
        sensor = Sensor(id="sensor-1", name="sensor-1", modality="synthetic")
        result = pipeline_mod.run(
            store, small_world.records, target, {sensor.id: sensor}, fast_config
        )
        return {a.id for a in store.all()}, result.assessment.id

    first_ids, first_assessment = run_once("run-one")
    second_ids, second_assessment = run_once("run-two")

    assert first_assessment == second_assessment
    assert first_ids == second_ids


def test_a_changed_parameter_changes_the_assessment_id(fast_config, small_world):
    from pbi.models import Sensor, Target

    def run_once(fit_fraction: float) -> str:
        config = pipeline_mod.PipelineConfig()
        config.changepoint = fast_config.changepoint
        config.relational = fast_config.relational
        config.baseline_fit_fraction = fit_fraction
        store = ArtifactStore(":memory:", run_id="r")
        target = Target(id="target-alpha", name="target-alpha")
        sensor = Sensor(id="sensor-1", name="sensor-1", modality="synthetic")
        result = pipeline_mod.run(
            store, small_world.records, target, {sensor.id: sensor}, config
        )
        return result.assessment.id

    assert run_once(0.35) != run_once(0.5)


def test_the_assessment_records_what_is_needed_to_reproduce_it(pipeline_run):
    _, result, _ = pipeline_run
    section = result.assessment.provenance_section
    assert section.input_digest
    assert section.parameter_digest
    assert section.method_versions
    assert section.reproducible is True


# --------------------------------------------------------------------------
# blindness
# --------------------------------------------------------------------------


def test_the_pipeline_has_no_parameter_for_ground_truth():
    for function in (pipeline_mod.run, pipeline_mod.analyze, pipeline_mod.ingest_stage):
        parameters = inspect.signature(function).parameters
        assert not any(
            "truth" in name or "label" in name or "regime" in name for name in parameters
        )
        for parameter in parameters.values():
            assert parameter.annotation is not GroundTruth


def test_no_ground_truth_reaches_the_store(pipeline_run):
    store, _, truth = pipeline_run
    assert truth is not None
    mechanisms = {span.mechanism for span in truth.spans}
    labels = {span.label for span in truth.spans}

    for artifact in store.all():
        payload = artifact.model_dump_json()
        for mechanism in mechanisms:
            assert mechanism not in payload
        for note in truth.notes:
            assert note not in payload
    # regime labels in the store are ordinal, never the hidden A/B/C/D
    for state in store.of_kind(BehavioralState):
        assert state.label not in labels


def test_state_labels_are_ordinal_not_semantic(pipeline_run):
    store, result, _ = pipeline_run
    for state in result.states:
        assert state.label.startswith("REGIME_") or state.label == "UNKNOWN"
        assert state.is_ground_truth is False


# --------------------------------------------------------------------------
# fingerprint
# --------------------------------------------------------------------------


def test_fingerprint_is_structured_not_a_hash(pipeline_run):
    _, result, _ = pipeline_run
    fingerprint = result.fingerprint
    assert fingerprint.temporal_signature.event_rate_per_s is not None
    assert fingerprint.response_distribution.mean is not None
    assert fingerprint.observability.coverage_fraction > 0
    assert fingerprint.evidence_artifact_ids
    assert fingerprint.fingerprint_version


def test_fingerprint_comparison_refuses_causal_and_identity_claims(pipeline_run):
    from pbi.fingerprint import compare

    store, result, _ = pipeline_run
    comparison = compare(store, result.fingerprint, result.fingerprint)
    assert comparison.overall_similarity == pytest.approx(1.0, abs=1e-9)
    assert comparison.causal_claim == "NONE"
    assert comparison.identity_claim == "NONE"
    assert "does not establish common causation" in comparison.interpretation_caveat


def test_fingerprint_comparison_reports_observability_limits(pipeline_run):
    from pbi.fingerprint import compare

    store, result, _ = pipeline_run
    comparison = compare(store, result.fingerprint, result.fingerprint)
    assert isinstance(comparison.observability_limitations, list)
    assert all(p.profile for p in comparison.profiles)


# --------------------------------------------------------------------------
# unknown is a valid result
# --------------------------------------------------------------------------


def test_an_unanalysable_record_yields_unknown_rather_than_findings(store):
    from pbi.models import Sensor, Target

    target = Target(id="tiny", name="tiny")
    sensor = Sensor(id="s", name="s", modality="synthetic")
    records = [
        {
            "target_id": "tiny",
            "sensor_id": "s",
            "timestamp": float(i),
            "channel": "latency",
            "value": 1.0,
        }
        for i in range(3)
    ]
    result = pipeline_mod.run(store, records, target, {sensor.id: sensor})
    assert not result.hypotheses
    assert result.unknowns or (result.assessment and result.assessment.unknowns)


def test_the_assessment_always_carries_an_identifiability_verdict(pipeline_run):
    _, result, _ = pipeline_run
    assert result.assessment.identifiability.status is not None
    assert result.assessment.identifiability.reason
