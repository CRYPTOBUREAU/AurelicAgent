"""Synthetic worlds with hidden ground truth.

The generator returns two objects: a list of raw records, and a
:class:`GroundTruth`.  Nothing in :mod:`pbi` accepts a ``GroundTruth``; the
pipeline's entry point takes records only, and ``tests/test_blind.py`` asserts
that no ground-truth object ever reaches the artifact store.  Withholding
ground truth is therefore a property of the type signatures rather than of the
experimenter's discipline.

Four regimes, per PBI-ARCH-001 §20:

``A``  stable periodic behavior — clock-like, 60 s period, low jitter
``B``  a changed regime — 25 s period, higher latency, different value scale
``C``  a noisy regime — Poisson timing at A's *average* rate, with a
       broad latency distribution that overlaps both A and B
``D``  an adversarial mimic of A — two interleaved 120 s streams offset by
       60 s, producing A's apparent period and matched latency moments from a
       completely different mechanism

Regime C is what makes the benchmark worth running: it has A's mean rate and
sits between A and B in value, so any estimator that classifies by central
tendency alone will confuse it with both.  Regime D is what makes the
fingerprint honest: it is *supposed* to be indistinguishable, and a system
that separates it is either lucky or overfitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

SECONDS = 1.0
DEFAULT_SEED = 20240115


class RegimeSpan(BaseModel):
    """Hidden truth: which mechanism generated a span of time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: Literal["A", "B", "C", "D"]
    start: float
    end: float
    mechanism: str


class GroundTruth(BaseModel):
    """Everything the inference pipeline is not allowed to see."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str
    seed: int
    target_id: str
    spans: list[RegimeSpan] = Field(default_factory=list)
    changepoints: list[float] = Field(default_factory=list)
    injected_anomalies: list[float] = Field(default_factory=list)
    #: pairs of channels that share a common driver, and the driver
    confounded_pairs: list[tuple[str, str, str]] = Field(default_factory=list)
    #: pairs that are statistically associated but causally independent
    coincidental_pairs: list[tuple[str, str]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


@dataclass
class WorldData:
    """A scenario: records for the pipeline, truth for the evaluator only."""

    records: list[dict[str, Any]] = field(default_factory=list)
    ground_truth: GroundTruth | None = None

    def channels(self) -> list[str]:
        return sorted({r["channel"] for r in self.records})


# --------------------------------------------------------------------------
# event generators
# --------------------------------------------------------------------------


def periodic_times(
    start: float, end: float, period: float, jitter_s: float, rng: np.random.Generator
) -> list[float]:
    """Clock-like events with Gaussian jitter around the grid."""
    grid = np.arange(start, end, period)
    noise = rng.normal(0.0, jitter_s, size=grid.size)
    times = np.sort(grid + noise)
    return [float(t) for t in times if start <= t < end]


def poisson_times(
    start: float, end: float, rate_per_s: float, rng: np.random.Generator
) -> list[float]:
    """Memoryless events: same average rate, no rhythm at all."""
    times: list[float] = []
    t = start
    while t < end:
        t += float(rng.exponential(1.0 / max(rate_per_s, 1e-9)))
        if t < end:
            times.append(float(t))
    return times


def interleaved_times(
    start: float, end: float, period: float, offset: float, jitter_s: float,
    rng: np.random.Generator,
) -> list[float]:
    """Two slow streams that together imitate a faster clock.

    The apparent inter-event interval is ``period / 2`` and the apparent
    regularity is high, but nothing in the mechanism runs at that interval.
    """
    a = periodic_times(start, end, period, jitter_s, rng)
    b = periodic_times(start + offset, end, period, jitter_s, rng)
    return sorted(a + b)


# --------------------------------------------------------------------------
# regimes
# --------------------------------------------------------------------------

REGIME_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "mechanism": "periodic scheduler, 60 s period, low jitter",
        "period": 60.0,
        "jitter": 2.5,
        "latency_mean": 100.0,
        "latency_sd": 8.0,
    },
    "B": {
        "mechanism": "periodic scheduler, 25 s period, elevated latency",
        "period": 25.0,
        "jitter": 3.0,
        "latency_mean": 160.0,
        "latency_sd": 12.0,
    },
    "C": {
        "mechanism": "memoryless arrivals at regime A's mean rate, broad latency",
        "rate": 1.0 / 60.0,
        "latency_mean": 130.0,
        "latency_sd": 40.0,
    },
    "D": {
        "mechanism": "two interleaved 120 s streams imitating regime A",
        "period": 120.0,
        "offset": 60.0,
        "jitter": 2.5,
        "latency_mean": 100.0,
        "latency_sd": 8.0,
    },
}


def _regime_events(
    label: str, start: float, end: float, rng: np.random.Generator
) -> tuple[list[float], list[float]]:
    spec = REGIME_SPECS[label]
    if label == "C":
        times = poisson_times(start, end, spec["rate"], rng)
    elif label == "D":
        times = interleaved_times(
            start, end, spec["period"], spec["offset"], spec["jitter"], rng
        )
    else:
        times = periodic_times(start, end, spec["period"], spec["jitter"], rng)
    latencies = [
        float(max(1.0, rng.normal(spec["latency_mean"], spec["latency_sd"])))
        for _ in times
    ]
    return times, latencies


def _record(target: str, sensor: str, t: float, channel: str, value: float) -> dict[str, Any]:
    return {
        "target_id": target,
        "sensor_id": sensor,
        "timestamp": round(float(t), 6),
        "channel": channel,
        "value": round(float(value), 6),
        "unit": "ms" if channel == "latency" else None,
        "attributes": {},
    }


# --------------------------------------------------------------------------
# scenarios
# --------------------------------------------------------------------------


def scenario_regime_sequence(
    seed: int = DEFAULT_SEED,
    target_id: str = "target-alpha",
    span_s: float = 7200.0,
    order: tuple[str, ...] = ("A", "B", "C", "A"),
) -> WorldData:
    """The primary benchmark: four consecutive regimes with known boundaries."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    spans: list[RegimeSpan] = []
    changepoints: list[float] = []

    for index, label in enumerate(order):
        start = index * span_s
        end = start + span_s
        if index > 0:
            changepoints.append(start)
        spans.append(
            RegimeSpan(
                label=label,  # type: ignore[arg-type]
                start=start,
                end=end,
                mechanism=REGIME_SPECS[label]["mechanism"],
            )
        )
        times, latencies = _regime_events(label, start, end, rng)
        for t, latency in zip(times, latencies):
            records.append(_record(target_id, "sensor-1", t, "latency", latency))

    records.sort(key=lambda r: r["timestamp"])
    return WorldData(
        records=records,
        ground_truth=GroundTruth(
            scenario="regime_sequence",
            seed=seed,
            target_id=target_id,
            spans=spans,
            changepoints=changepoints,
            notes=[
                "regime C has regime A's mean event rate; a rate-only classifier "
                "cannot separate them",
                "the final regime is A again; a system that cannot recognise a "
                "return to a prior regime will label it as new",
            ],
        ),
    )


def scenario_mimicry(
    seed: int = DEFAULT_SEED + 1,
    span_s: float = 14400.0,
) -> tuple[WorldData, WorldData]:
    """Regime A and its adversarial mimic D, as two separate targets."""
    rng_a = np.random.default_rng(seed)
    rng_d = np.random.default_rng(seed + 1000)

    def build(label: str, target_id: str, rng: np.random.Generator) -> WorldData:
        times, latencies = _regime_events(label, 0.0, span_s, rng)
        records = [
            _record(target_id, "sensor-1", t, "latency", latency)
            for t, latency in zip(times, latencies)
        ]
        return WorldData(
            records=records,
            ground_truth=GroundTruth(
                scenario="mimicry",
                seed=seed,
                target_id=target_id,
                spans=[
                    RegimeSpan(
                        label=label,  # type: ignore[arg-type]
                        start=0.0,
                        end=span_s,
                        mechanism=REGIME_SPECS[label]["mechanism"],
                    )
                ],
                notes=[
                    "D is designed to be behaviorally indistinguishable from A; a "
                    "high fingerprint similarity here is the correct result and is "
                    "not evidence of common origin"
                ],
            ),
        )

    return build("A", "target-genuine", rng_a), build("D", "target-mimic", rng_d)


def scenario_confounding(
    seed: int = DEFAULT_SEED + 2,
    span_s: float = 21600.0,
    window_s: float = 600.0,
) -> WorldData:
    """Two channels driven by a third: X and Y correlate, Z explains both."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    target = "target-confounded"
    n = int(span_s / window_s)

    for index in range(n):
        base = index * window_s
        driver = 50.0 + 30.0 * np.sin(2 * np.pi * index / 12.0)
        for k in range(12):
            t = base + k * (window_s / 12.0)
            records.append(_record(target, "sensor-z", t, "driver", driver + rng.normal(0, 2)))
            records.append(
                _record(target, "sensor-x", t + 1.0, "alpha", driver * 1.5 + rng.normal(0, 6))
            )
            records.append(
                _record(target, "sensor-y", t + 2.0, "beta", driver * 0.8 + rng.normal(0, 4))
            )

    records.sort(key=lambda r: r["timestamp"])
    return WorldData(
        records=records,
        ground_truth=GroundTruth(
            scenario="confounding",
            seed=seed,
            target_id=target,
            confounded_pairs=[("alpha", "beta", "driver")],
            notes=[
                "alpha and beta have no path between them; both are functions of "
                "driver plus independent noise"
            ],
        ),
    )


def scenario_coincidence(
    seed: int = DEFAULT_SEED + 3,
    span_s: float = 21600.0,
) -> WorldData:
    """Two independent processes with near-equal periods."""
    rng = np.random.default_rng(seed)
    target = "target-coincidence"
    records: list[dict[str, Any]] = []

    # Periods are close but unequal: the two streams drift slowly through
    # phase, so over any finite window they spend long stretches apparently
    # locked together.  Nothing connects them.
    for channel, period, sensor in (("gamma", 60.0, "sensor-g"), ("delta", 61.5, "sensor-d")):
        times = periodic_times(0.0, span_s, period, 1.5, rng)
        for t in times:
            records.append(_record(target, sensor, t, channel, float(rng.normal(50, 5))))

    records.sort(key=lambda r: r["timestamp"])
    return WorldData(
        records=records,
        ground_truth=GroundTruth(
            scenario="coincidence",
            seed=seed,
            target_id=target,
            coincidental_pairs=[("gamma", "delta")],
            notes=[
                "the two processes share no state; their apparent synchronisation "
                "is a consequence of similar periods and a finite window"
            ],
        ),
    )


def scenario_baseline_poisoning(
    seed: int = DEFAULT_SEED + 4,
    span_s: float = 21600.0,
    poison_start: float = 1200.0,
    poison_end: float = 4800.0,
) -> WorldData:
    """Regime A throughout, with anomalous behavior inside the baseline window."""
    rng = np.random.default_rng(seed)
    target = "target-poisoned"
    times, latencies = _regime_events("A", 0.0, span_s, rng)
    records: list[dict[str, Any]] = []
    injected: list[float] = []

    for t, latency in zip(times, latencies):
        if poison_start <= t < poison_end:
            latency = latency * 2.6
            injected.append(t)
        records.append(_record(target, "sensor-1", t, "latency", latency))

    return WorldData(
        records=records,
        ground_truth=GroundTruth(
            scenario="baseline_poisoning",
            seed=seed,
            target_id=target,
            injected_anomalies=injected,
            notes=[
                "the anomalous span sits inside the default historical baseline "
                "fitting window, so the baseline learns it as ordinary"
            ],
        ),
    )


def scenario_sparse_sampling(
    seed: int = DEFAULT_SEED + 5,
    span_s: float = 21600.0,
    keep_probability: float = 0.18,
) -> WorldData:
    """Regime A observed through a lossy sensor."""
    rng = np.random.default_rng(seed)
    target = "target-sparse"
    times, latencies = _regime_events("A", 0.0, span_s, rng)
    records = [
        _record(target, "sensor-lossy", t, "latency", latency)
        for t, latency in zip(times, latencies)
        if rng.random() < keep_probability
    ]
    return WorldData(
        records=records,
        ground_truth=GroundTruth(
            scenario="sparse_sampling",
            seed=seed,
            target_id=target,
            spans=[
                RegimeSpan(
                    label="A", start=0.0, end=span_s,
                    mechanism=REGIME_SPECS["A"]["mechanism"],
                )
            ],
            notes=[
                f"the underlying process is unchanged regime A; only {keep_probability:.0%} "
                "of its events were recorded, so any detected change is an artifact"
            ],
        ),
    )


def scenario_collision(seed: int = DEFAULT_SEED + 6, span_s: float = 14400.0) -> tuple[WorldData, WorldData]:
    """Two targets, different mechanisms, matched summary statistics."""
    rng_1 = np.random.default_rng(seed)
    rng_2 = np.random.default_rng(seed + 77)

    # mechanism 1: periodic with Gaussian latency
    times_1, latencies_1 = _regime_events("A", 0.0, span_s, rng_1)
    records_1 = [
        _record("target-c1", "sensor-1", t, "latency", v)
        for t, v in zip(times_1, latencies_1)
    ]

    # mechanism 2: periodic with the same moments produced by a two-point mixture
    times_2 = periodic_times(0.0, span_s, 60.0, 2.5, rng_2)
    latencies_2 = [
        100.0 + (8.0 if rng_2.random() < 0.5 else -8.0) for _ in times_2
    ]
    records_2 = [
        _record("target-c2", "sensor-2", t, "latency", v)
        for t, v in zip(times_2, latencies_2)
    ]

    def truth(target_id: str, mechanism: str) -> GroundTruth:
        return GroundTruth(
            scenario="collision",
            seed=seed,
            target_id=target_id,
            notes=[mechanism],
        )

    return (
        WorldData(records_1, truth("target-c1", "Gaussian latency around 100 ms")),
        WorldData(records_2, truth("target-c2", "two-point latency mixture at 92/108 ms")),
    )


SCENARIOS = {
    "regime_sequence": scenario_regime_sequence,
    "confounding": scenario_confounding,
    "coincidence": scenario_coincidence,
    "baseline_poisoning": scenario_baseline_poisoning,
    "sparse_sampling": scenario_sparse_sampling,
}
