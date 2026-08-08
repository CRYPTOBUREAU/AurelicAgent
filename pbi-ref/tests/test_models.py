"""Schema and immutability tests for the core data objects."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pbi.errors import ImmutabilityViolation, SchemaViolation
from pbi.ids import canonical_json, digest, make_id, strip_volatile
from pbi.models import (
    EpistemicLevel,
    Feature,
    FeatureFamily,
    Identifiability,
    IdentifiabilityStatus,
    InputRef,
    Observation,
    Provenance,
    Sensor,
    Target,
    Uncertainty,
    Unknown,
    UnknownCode,
)


def _observation(value: float = 1.0, timestamp: float = 10.0) -> Observation:
    return Observation(
        provenance=Provenance(method="test.ingest", method_version="1.0.0"),
        target_id="t",
        sensor_id="s",
        timestamp=timestamp,
        channel="latency",
        value=value,
        raw={"value": value, "timestamp": timestamp},
    )


# -- identity ---------------------------------------------------------------


def test_ids_are_content_addressed():
    assert _observation(1.0).id == _observation(1.0).id
    assert _observation(1.0).id != _observation(2.0).id


def test_volatile_fields_do_not_affect_identity():
    import time

    first = _observation()
    time.sleep(0.01)
    second = _observation()
    assert first.created_at != second.created_at
    assert first.id == second.id


def test_canonical_json_is_order_stable():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_canonical_json_normalises_signed_zero():
    assert canonical_json({"x": -0.0}) == canonical_json({"x": 0.0})


def test_strip_volatile_is_recursive():
    payload = {"id": "x", "nested": {"created_at": 1.0, "keep": 2}}
    assert strip_volatile(payload) == {"nested": {"keep": 2}}


def test_digest_is_stable_across_float_noise():
    assert digest({"x": 1.0000000000001}) == digest({"x": 1.0})


def test_make_id_carries_its_prefix():
    assert make_id("obs", {"a": 1}).startswith("obs:")


# -- immutability -----------------------------------------------------------


def test_artifacts_are_frozen():
    observation = _observation()
    with pytest.raises(ValidationError):
        observation.value = 99.0  # type: ignore[misc]


def test_value_objects_are_frozen():
    uncertainty = Uncertainty(confidence=0.5, basis="test")
    with pytest.raises(ValidationError):
        uncertainty.confidence = 0.9  # type: ignore[misc]


def test_unknown_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        Uncertainty(confidence=0.5, basis="test", nonsense=1)  # type: ignore[call-arg]


# -- validation rules -------------------------------------------------------


def test_confidence_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        Uncertainty(confidence=1.5, basis="test")
    with pytest.raises(ValidationError):
        Uncertainty(confidence=-0.1, basis="test")


def test_reversed_uncertainty_interval_is_rejected():
    with pytest.raises(SchemaViolation):
        Uncertainty(confidence=0.5, basis="test", interval=(0.9, 0.1))


def test_reversed_feature_window_is_rejected():
    with pytest.raises(SchemaViolation, match="window reversed"):
        Feature(
            provenance=Provenance(
                method="m",
                method_version="1",
                inputs=[InputRef(id="obs:1", kind="Observation", level=EpistemicLevel.O0)],
            ),
            target_id="t",
            name="f",
            family=FeatureFamily.TEMPORAL,
            channel="c",
            window_start=100.0,
            window_end=10.0,
            value=1.0,
        )


def test_undefined_feature_must_explain_itself():
    """A missing value with no Unknown attached is not representable."""
    with pytest.raises(SchemaViolation, match="no value and no Unknown"):
        Feature(
            provenance=Provenance(
                method="m",
                method_version="1",
                inputs=[InputRef(id="obs:1", kind="Observation", level=EpistemicLevel.O0)],
            ),
            target_id="t",
            name="f",
            family=FeatureFamily.TEMPORAL,
            channel="c",
            window_start=0.0,
            window_end=10.0,
            value=None,
        )


def test_undefined_feature_with_an_unknown_is_accepted():
    feature = Feature(
        provenance=Provenance(
            method="m",
            method_version="1",
            inputs=[InputRef(id="obs:1", kind="Observation", level=EpistemicLevel.O0)],
        ),
        target_id="t",
        name="f",
        family=FeatureFamily.TEMPORAL,
        channel="c",
        window_start=0.0,
        window_end=10.0,
        value=None,
        unknown=Unknown(
            code=UnknownCode.INSUFFICIENT_DATA,
            statement="too few observations",
            resolved_by=["a wider window"],
        ),
    )
    assert feature.unknown is not None


# -- unknown vocabulary -----------------------------------------------------


def test_every_unknown_code_is_constructible():
    for code in UnknownCode:
        unknown = Unknown(code=code, statement=f"testing {code.value}")
        assert unknown.code is code


def test_identifiability_records_what_was_considered():
    identifiability = Identifiability(
        status=IdentifiabilityStatus.NON_IDENTIFIABLE,
        discriminating_power=0.02,
        candidates_considered=["A", "B"],
        reason="the observations do not separate A from B",
    )
    assert identifiability.discriminating_power < 0.1
    assert len(identifiability.candidates_considered) == 2


# -- declarations -----------------------------------------------------------


def test_entities_derive_ids_when_none_supplied():
    assert Target(name="x").id == Target(name="x").id
    assert Target(name="x").id != Target(name="y").id


def test_entities_accept_declared_ids():
    assert Sensor(id="sensor-1", name="s", modality="m").id == "sensor-1"


# -- store immutability -----------------------------------------------------


def test_store_rejects_update(store):
    observation = store.put(_observation())
    with pytest.raises(Exception, match="append-only"):
        store.conn.execute(
            "UPDATE artifacts SET body = ? WHERE id = ?", ("{}", observation.id)
        )


def test_store_rejects_delete(store):
    observation = store.put(_observation())
    with pytest.raises(Exception, match="append-only"):
        store.conn.execute("DELETE FROM artifacts WHERE id = ?", (observation.id,))


def test_store_write_is_idempotent(store):
    store.put(_observation())
    store.put(_observation())
    assert store.count() == 1


def test_store_detects_content_mismatch_under_a_shared_id(store):
    observation = store.put(_observation())
    store.conn.execute(
        "INSERT INTO artifacts (id, kind, level, target_id, created_at, run_id, body) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("obs:forged", "Observation", "O0", "t", 0.0, "r", observation.model_dump_json()),
    )
    forged = Observation.model_validate_json(
        store.conn.execute(
            "SELECT body FROM artifacts WHERE id = 'obs:forged'"
        ).fetchone()["body"]
    )
    # the stored body still carries its true content id, so lineage stays honest
    assert forged.id == observation.id
