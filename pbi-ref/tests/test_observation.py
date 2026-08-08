"""Ingest, validation, normalisation and the immutability of raw records."""

from __future__ import annotations

from pbi.models import InvalidationReason, NormalizedObservation, Observation
from pbi.observation import ValidationPolicy, ingest, invalidate, normalize


def _records(n: int = 5) -> list[dict]:
    return [
        {
            "target_id": "target-test",
            "sensor_id": "sensor-test",
            "timestamp": 100.0 + 10 * i,
            "channel": "latency",
            "value": 50.0 + i,
            "unit": "ms",
        }
        for i in range(n)
    ]


def test_valid_records_are_accepted(store, target, sensor):
    report = ingest(store, _records(), target, {sensor.id: sensor})
    assert report.n_accepted == 5
    assert report.n_rejected == 0


def test_missing_field_is_rejected_not_repaired(store, target, sensor):
    bad = _records(1)
    del bad[0]["channel"]
    report = ingest(store, bad, target, {sensor.id: sensor})
    assert report.n_accepted == 0
    assert "channel" in report.rejected[0].detail


def test_non_numeric_value_is_rejected(store, target, sensor):
    bad = _records(1)
    bad[0]["value"] = "fast"
    report = ingest(store, bad, target, {sensor.id: sensor})
    assert report.n_rejected == 1


def test_nan_timestamp_is_rejected(store, target, sensor):
    bad = _records(1)
    bad[0]["timestamp"] = float("nan")
    report = ingest(store, bad, target, {sensor.id: sensor})
    assert report.n_rejected == 1


def test_out_of_range_value_is_rejected_under_policy(store, target, sensor):
    policy = ValidationPolicy(value_range=(0.0, 10.0))
    report = ingest(store, _records(3), target, {sensor.id: sensor}, policy)
    assert report.n_accepted == 0
    assert all("outside declared range" in r.detail for r in report.rejected)


def test_non_monotonic_time_is_rejected_under_policy(store, target, sensor):
    records = _records(3)
    records[2]["timestamp"] = 0.0
    policy = ValidationPolicy(require_monotonic_time=True)
    report = ingest(store, records, target, {sensor.id: sensor}, policy)
    assert report.n_accepted == 2
    assert "precedes previous" in report.rejected[0].detail


def test_exact_duplicates_collapse_by_content_identity(store, target, sensor):
    records = _records(2) + _records(2)
    report = ingest(store, records, target, {sensor.id: sensor})
    assert report.n_accepted == 2
    assert report.duplicates_collapsed == 2


def test_rejections_are_reported_not_dropped(store, target, sensor):
    records = _records(2)
    records.append({"target_id": "t"})
    report = ingest(store, records, target, {sensor.id: sensor})
    assert report.n_accepted + report.n_rejected == 3
    assert "ingest: 2 accepted, 1 rejected" in report.summary()


def test_raw_record_is_retained_verbatim(store, target, sensor):
    report = ingest(store, _records(1), target, {sensor.id: sensor})
    observation = report.accepted[0]
    assert observation.raw["timestamp"] == 100.0
    assert observation.raw["unit"] == "ms"


def test_sensor_descriptor_is_recorded_on_every_observation(store, target, sensor):
    report = ingest(store, _records(1), target, {sensor.id: sensor})
    parameters = report.accepted[0].provenance.parameters
    assert parameters["sensor"]["name"] == "sensor-test"
    assert parameters["target"]["name"] == "target-test"


def test_ingest_declares_its_assumptions(store, target, sensor):
    report = ingest(store, _records(1), target, {sensor.id: sensor})
    names = {a.name for a in report.accepted[0].provenance.assumptions}
    assert "absence_is_not_evidence" not in names  # that one belongs to features
    assert "record_completeness" in names
    assert "sensor_timestamps_trusted" in names


# -- normalisation ----------------------------------------------------------


def test_normalisation_creates_a_new_artifact_and_leaves_the_raw_one(store, target, sensor):
    report = ingest(store, _records(2), target, {sensor.id: sensor})
    normalized = normalize(store, report.accepted, unit_scale={"latency": 0.001})

    assert len(normalized) == 2
    assert all(isinstance(n, NormalizedObservation) for n in normalized)
    assert normalized[0].value == report.accepted[0].value * 0.001
    # the raw record is untouched and still readable
    raw = store.get(report.accepted[0].id)
    assert raw.value == 50.0
    assert normalized[0].source_observation_id == report.accepted[0].id


def test_normalisation_records_its_transformations(store, target, sensor):
    report = ingest(store, _records(1), target, {sensor.id: sensor})
    normalized = normalize(store, report.accepted, unit_scale={"latency": 2.0})
    assert "value *= 2.0 (latency)" in normalized[0].transformations


# -- invalidation -----------------------------------------------------------


def test_invalidation_does_not_overwrite_the_observation(store, target, sensor):
    report = ingest(store, _records(3), target, {sensor.id: sensor})
    victim = report.accepted[1]

    invalidation, replacement = invalidate(
        store, victim, InvalidationReason.SENSOR_FAULT, "sensor reported a stuck value"
    )

    assert replacement is None
    assert store.get(victim.id).value == victim.value  # A is still there, unchanged
    assert invalidation.observation_id == victim.id
    effective = store.effective_observations(target.id)
    assert victim.id not in {o.id for o in effective}
    assert len(effective) == 2


def test_a_to_b_replacement_keeps_all_three_records(store, target, sensor):
    """Observation A -> invalidated -> Observation B is three records, not an edit."""
    report = ingest(store, _records(3), target, {sensor.id: sensor})
    victim = report.accepted[1]
    corrected = dict(victim.raw, value=999.0)

    invalidation, replacement = invalidate(
        store,
        victim,
        InvalidationReason.EXTERNAL_CORRECTION,
        "upstream issued a correction",
        replacement_record=corrected,
        target=target,
        sensors={sensor.id: sensor},
    )

    assert replacement is not None
    assert replacement.supersedes == victim.id
    assert invalidation.replacement_observation_id == replacement.id
    # all three are independently retrievable
    assert store.get(victim.id).value == victim.value
    assert store.get(replacement.id).value == 999.0
    assert store.get(invalidation.id).observation_id == victim.id


def test_invalidation_propagates_to_normalised_restatements(store, target, sensor):
    report = ingest(store, _records(3), target, {sensor.id: sensor})
    normalize(store, report.accepted)
    invalidate(store, report.accepted[0], InvalidationReason.DUPLICATE, "duplicate")

    analysis = store.analysis_observations(target.id)
    sources = {getattr(o, "source_observation_id", None) for o in analysis}
    assert report.accepted[0].id not in sources
    assert len(analysis) == 2


def test_invalidated_observations_remain_in_the_store(store, target, sensor):
    report = ingest(store, _records(2), target, {sensor.id: sensor})
    invalidate(store, report.accepted[0], InvalidationReason.CLOCK_ERROR, "clock jumped")
    assert len(store.of_kind(Observation, target_id=target.id)) == 2
    assert len(store.effective_observations(target.id)) == 1
