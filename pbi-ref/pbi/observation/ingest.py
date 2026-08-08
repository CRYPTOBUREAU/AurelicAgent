"""Ingest, validation, normalisation and invalidation of observations.

Ingest is the only place in the system where data crosses from "outside" to
"inside".  Three properties are established here and relied on everywhere
downstream:

*Rejection is explicit.*  A record that fails validation does not become a
low-quality observation; it becomes a :class:`Rejection` with a reason, and it
is reported.  Silent dropping would make coverage figures a fiction.

*Exact duplicates collapse by identity.*  Ids are content digests, so two
byte-identical records produce one artifact.  This is deliberate: it removes
the commonest source of double-counted evidence at the earliest possible
point.  Near-duplicates are *not* collapsed and remain a live hazard (see
docs/limitations.md).

*Normalisation is additive.*  It emits a new O0 artifact whose provenance
points at the raw one.  The raw record is never edited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..errors import IngestRejection
from ..models import (
    Assumption,
    InvalidationReason,
    NormalizedObservation,
    Observation,
    ObservationInvalidation,
    Provenance,
    Sensor,
    Target,
)
from ..provenance import ArtifactStore

METHOD = "observation.ingest"
METHOD_VERSION = "1.0.0"
NORMALIZE_METHOD = "observation.normalize"
NORMALIZE_VERSION = "1.0.0"

REQUIRED_FIELDS = ("target_id", "sensor_id", "timestamp", "channel")


@dataclass
class Rejection:
    """A record that could not become an observation, and why."""

    record: dict[str, Any]
    reason: str
    detail: str


@dataclass
class IngestReport:
    accepted: list[Observation] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    duplicates_collapsed: int = 0

    @property
    def n_accepted(self) -> int:
        return len(self.accepted)

    @property
    def n_rejected(self) -> int:
        return len(self.rejected)

    def summary(self) -> str:
        return (
            f"ingest: {self.n_accepted} accepted, {self.n_rejected} rejected, "
            f"{self.duplicates_collapsed} exact duplicates collapsed"
        )


@dataclass
class ValidationPolicy:
    """Declared limits against which raw records are checked.

    These are *policy*, not findings: a record outside ``value_range`` is
    rejected as unusable, which is a different act from detecting an anomaly.
    Conflating the two would let the ingest layer quietly define what counts
    as normal behavior.
    """

    value_range: tuple[float, float] | None = None
    require_monotonic_time: bool = False
    max_timestamp_gap_s: float | None = None
    allowed_channels: tuple[str, ...] | None = None


def _validate(record: dict[str, Any], policy: ValidationPolicy, last_ts: float | None) -> None:
    for field_name in REQUIRED_FIELDS:
        if field_name not in record or record[field_name] is None:
            raise IngestRejection(f"missing required field {field_name!r}")

    ts = record["timestamp"]
    if not isinstance(ts, (int, float)) or isinstance(ts, bool):
        raise IngestRejection(f"timestamp is not numeric: {ts!r}")
    if ts != ts or ts in (float("inf"), float("-inf")):
        raise IngestRejection(f"timestamp is not finite: {ts!r}")

    value = record.get("value")
    if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        raise IngestRejection(f"value is not numeric: {value!r}")
    if value is not None and value != value:
        raise IngestRejection("value is NaN")

    if policy.value_range is not None and value is not None:
        lo, hi = policy.value_range
        if not (lo <= value <= hi):
            raise IngestRejection(f"value {value} outside declared range [{lo}, {hi}]")

    if policy.allowed_channels is not None and record["channel"] not in policy.allowed_channels:
        raise IngestRejection(f"channel {record['channel']!r} not declared by policy")

    if policy.require_monotonic_time and last_ts is not None and ts < last_ts:
        raise IngestRejection(f"timestamp {ts} precedes previous {last_ts} under monotonic policy")


def ingest(
    store: ArtifactStore,
    records: list[dict[str, Any]],
    target: Target,
    sensors: dict[str, Sensor],
    policy: ValidationPolicy | None = None,
) -> IngestReport:
    """Turn raw records into immutable :class:`Observation` artifacts."""
    policy = policy or ValidationPolicy()
    report = IngestReport()
    last_ts: float | None = None
    seen: set[str] = set()

    for record in records:
        try:
            _validate(record, policy, last_ts)
        except IngestRejection as exc:
            report.rejected.append(
                Rejection(record=dict(record), reason=type(exc).__name__, detail=str(exc))
            )
            continue

        sensor = sensors.get(str(record["sensor_id"]))
        sensor_descriptor = sensor.model_dump(mode="json") if sensor else {"id": record["sensor_id"]}

        provenance = Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={
                "policy": {
                    "value_range": list(policy.value_range) if policy.value_range else None,
                    "require_monotonic_time": policy.require_monotonic_time,
                    "allowed_channels": list(policy.allowed_channels)
                    if policy.allowed_channels
                    else None,
                },
                "sensor": sensor_descriptor,
                "target": target.model_dump(mode="json"),
            },
            inputs=[],
            assumptions=[
                Assumption(
                    name="sensor_timestamps_trusted",
                    statement=(
                        "Timestamps are taken as reported by the sensor; no clock "
                        "skew correction is applied."
                    ),
                    violated_if="two sensors disagree about the time of a shared event",
                ),
                Assumption(
                    name="record_completeness",
                    statement=(
                        "Absence of a record is treated as absence of observation, "
                        "not as absence of the event."
                    ),
                    violated_if="the sensor drops events silently under load",
                ),
            ],
            run_id=store.run_id,
        )

        observation = Observation(
            provenance=provenance,
            target_id=str(record["target_id"]),
            sensor_id=str(record["sensor_id"]),
            timestamp=float(record["timestamp"]),
            channel=str(record["channel"]),
            value=None if record.get("value") is None else float(record["value"]),
            unit=record.get("unit"),
            attributes={
                k: v
                for k, v in (record.get("attributes") or {}).items()
                if isinstance(v, (str, int, float, bool))
            },
            raw=dict(record),
        )

        if observation.id in seen:
            report.duplicates_collapsed += 1
            continue
        seen.add(observation.id)
        store.put(observation)
        report.accepted.append(observation)
        last_ts = observation.timestamp

    return report


def normalize(
    store: ArtifactStore,
    observations: list[Observation],
    unit_scale: dict[str, float] | None = None,
    time_offset_s: float = 0.0,
) -> list[NormalizedObservation]:
    """Emit normalised restatements of ``observations`` as new O0 artifacts."""
    unit_scale = unit_scale or {}
    out: list[NormalizedObservation] = []
    for obs in observations:
        transformations: list[str] = []
        value = obs.value
        scale = unit_scale.get(obs.channel)
        if scale is not None and value is not None:
            value = value * scale
            transformations.append(f"value *= {scale} ({obs.channel})")
        timestamp = obs.timestamp + time_offset_s
        if time_offset_s:
            transformations.append(f"timestamp += {time_offset_s}")
        if not transformations:
            transformations.append("identity")

        normalized = NormalizedObservation(
            provenance=Provenance(
                method=NORMALIZE_METHOD,
                method_version=NORMALIZE_VERSION,
                parameters={"unit_scale": unit_scale, "time_offset_s": time_offset_s},
                inputs=[obs.ref(role="raw_observation")],
                assumptions=[
                    Assumption(
                        name="linear_unit_conversion",
                        statement="Unit conversion is a pure multiplicative rescaling.",
                        violated_if="the sensor applies a non-linear transfer function",
                    )
                ],
                run_id=store.run_id,
            ),
            target_id=obs.target_id,
            sensor_id=obs.sensor_id,
            timestamp=timestamp,
            channel=obs.channel,
            value=value,
            unit=obs.unit,
            attributes=dict(obs.attributes),
            raw=dict(obs.raw),
            source_observation_id=obs.id,
            transformations=transformations,
        )
        store.put(normalized)
        out.append(normalized)
    return out


def invalidate(
    store: ArtifactStore,
    observation: Observation,
    reason: InvalidationReason,
    statement: str,
    replacement_record: dict[str, Any] | None = None,
    target: Target | None = None,
    sensors: dict[str, Sensor] | None = None,
) -> tuple[ObservationInvalidation, Observation | None]:
    """Record that ``observation`` should not be used; optionally add a successor.

    Observation A is not touched.  An invalidation record is appended, and if a
    corrected record is supplied it becomes Observation B — a separate artifact
    that names A in ``supersedes`` and is named back by the invalidation.
    A -> invalidated -> B is therefore three records, not one edit.
    """
    invalidation = ObservationInvalidation(
        provenance=Provenance(
            method="observation.invalidate",
            method_version="1.0.0",
            parameters={"reason": reason.value},
            inputs=[observation.ref(role="invalidated_observation")],
            run_id=store.run_id,
        ),
        target_id=observation.target_id,
        observation_id=observation.id,
        reason=reason,
        statement=statement,
    )

    replacement: Observation | None = None
    if replacement_record is not None:
        _validate(replacement_record, ValidationPolicy(), last_ts=None)
        sensor = (sensors or {}).get(str(replacement_record["sensor_id"]))
        replacement = Observation(
            provenance=Provenance(
                method="observation.replace",
                method_version="1.0.0",
                parameters={
                    "reason": reason.value,
                    "sensor": sensor.model_dump(mode="json") if sensor else None,
                    "target": target.model_dump(mode="json") if target else None,
                },
                # Observation is a ROOT artifact and may not declare inputs;
                # the link to its predecessor lives in ``supersedes`` and in the
                # invalidation record, both of which are queryable.
                inputs=[],
                run_id=store.run_id,
            ),
            target_id=str(replacement_record["target_id"]),
            sensor_id=str(replacement_record["sensor_id"]),
            timestamp=float(replacement_record["timestamp"]),
            channel=str(replacement_record["channel"]),
            value=None
            if replacement_record.get("value") is None
            else float(replacement_record["value"]),
            unit=replacement_record.get("unit"),
            attributes={
                k: v
                for k, v in (replacement_record.get("attributes") or {}).items()
                if isinstance(v, (str, int, float, bool))
            },
            raw=dict(replacement_record),
            supersedes=observation.id,
        )
        store.put(replacement)
        invalidation = ObservationInvalidation(
                provenance=invalidation.provenance,
                target_id=invalidation.target_id,
                observation_id=invalidation.observation_id,
                reason=invalidation.reason,
                statement=invalidation.statement,
                replacement_observation_id=replacement.id,
            )

    store.put(invalidation)
    return invalidation, replacement
