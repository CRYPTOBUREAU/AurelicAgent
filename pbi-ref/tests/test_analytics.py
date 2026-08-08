"""Unit tests for the analytical components: features, baselines, detectors,
change points and the state engine."""

from __future__ import annotations

import numpy as np
import pytest

from pbi.baseline import BaselineConfig, fit_contextual, fit_historical, fit_rolling
from pbi.baseline.engine import hour_of_day_bucket
from pbi.changepoint import ChangePointConfig
from pbi.changepoint import detect as detect_changepoints
from pbi.detection import AnomalyConfig, PeriodicityConfig
from pbi.detection import anomaly as anomaly_mod
from pbi.detection import periodicity as periodicity_mod
from pbi.features import FeatureConfig, extract
from pbi.features import numeric as num
from pbi.models import BaselineKind, PatternType
from pbi.observation import ingest, normalize
from pbi.state import UNKNOWN_LABEL, StateConfig, estimate
from pbi.synthetic import periodic_times, poisson_times


# --------------------------------------------------------------------------
# numeric primitives
# --------------------------------------------------------------------------


def test_mad_is_robust_to_a_single_outlier():
    clean = [10.0] * 20 + [11.0] * 20
    dirty = clean + [1000.0]
    assert abs(num.mad(clean) - num.mad(dirty)) < 1.0
    assert num.std(dirty) > 5 * num.std(clean)


def test_pearson_returns_none_for_a_constant_series():
    assert num.pearson(np.ones(10), np.arange(10.0)) is None


def test_partial_correlation_removes_a_common_driver():
    rng = np.random.default_rng(0)
    z = rng.normal(size=200)
    x = 2 * z + rng.normal(0, 0.2, size=200)
    y = 3 * z + rng.normal(0, 0.2, size=200)
    raw = num.pearson(x, y)
    partial = num.partial_correlation(x, y, z)
    assert raw is not None and partial is not None
    assert raw > 0.9
    assert abs(partial) < 0.3


def test_jensen_shannon_is_zero_for_identical_distributions():
    p = np.array([0.25, 0.25, 0.5])
    assert num.jensen_shannon_divergence(p, p) == pytest.approx(0.0, abs=1e-9)


def test_spectral_peak_finds_a_planted_period():
    """A sinusoid at 8 bins x 10 s = 80 s, chosen to land on an exact FFT bin."""
    counts = np.array([1.0 + np.sin(2 * np.pi * i / 8) for i in range(64)])
    period, ratio = num.spectral_peak(counts, bin_width_s=10.0, min_period_s=10, max_period_s=600)
    assert period == pytest.approx(80.0, rel=0.05)
    assert ratio > 0.9


def test_spectral_peak_is_ambiguous_between_harmonics():
    """A documented limitation, asserted rather than hoped for.

    A perfect impulse train puts equal power in every harmonic, so the
    "dominant" period is whichever harmonic lands on an exact bin.  The
    periodicity detector's limitations list says so; this pins the behavior.
    """
    counts = np.array([1.0 if i % 6 == 0 else 0.0 for i in range(64)])
    period, _ = num.spectral_peak(counts, bin_width_s=10.0, min_period_s=10, max_period_s=600)
    assert period is not None
    assert period != pytest.approx(60.0, rel=0.05)
    assert 60.0 % period == pytest.approx(0.0, abs=1e-6)


def test_motif_statistics_finds_a_repeated_shape():
    count, coverage, top = num.motif_statistics("abcabcabc", motif_length=3)
    assert count >= 1
    assert coverage > 0.5
    assert "abc" in top


# --------------------------------------------------------------------------
# feature engine
# --------------------------------------------------------------------------


def _ingest_times(store, target, sensor, times, values=None):
    values = values if values is not None else [100.0] * len(times)
    records = [
        {
            "target_id": target.id,
            "sensor_id": sensor.id,
            "timestamp": float(t),
            "channel": "latency",
            "value": float(v),
        }
        for t, v in zip(times, values)
    ]
    report = ingest(store, records, target, {sensor.id: sensor})
    return normalize(store, report.accepted)


def test_features_are_traceable_to_their_observations(store, target, sensor):
    rng = np.random.default_rng(1)
    times = periodic_times(0.0, 1800.0, 30.0, 1.0, rng)
    observations = _ingest_times(store, target, sensor, times)
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=600.0))

    rate = bundle.get("latency", "event_rate")
    assert rate is not None
    for feature in rate.features:
        assert feature.provenance.inputs, "a feature with no inputs is untraceable"
        for ref in feature.provenance.inputs:
            source = store.get(ref.id)
            assert source.kind in ("Observation", "NormalizedObservation")
            assert feature.window_start <= source.timestamp < feature.window_end


def test_event_rate_matches_the_planted_rate(store, target, sensor):
    rng = np.random.default_rng(2)
    times = periodic_times(0.0, 3600.0, 60.0, 0.5, rng)
    observations = _ingest_times(store, target, sensor, times)
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=600.0))
    rate = bundle.get("latency", "event_rate")
    values = [f.value for f in rate.features if f.value is not None]
    assert np.mean(values) == pytest.approx(1 / 60.0, rel=0.15)


def test_interval_cv_separates_a_clock_from_a_poisson_process(store, target, sensor):
    rng = np.random.default_rng(3)
    clock = _ingest_times(store, target, sensor, periodic_times(0, 3600, 30, 0.5, rng))
    clock_cv = extract(store, clock, target.id, FeatureConfig(window_s=600.0)).get(
        "latency", "iei_cv"
    )
    clock_values = [f.value for f in clock_cv.features if f.value is not None]

    store2 = type(store)(":memory:", run_id="poisson")
    noisy = _ingest_times(store2, target, sensor, poisson_times(0, 3600, 1 / 30, rng))
    noisy_cv = extract(store2, noisy, target.id, FeatureConfig(window_s=600.0)).get(
        "latency", "iei_cv"
    )
    noisy_values = [f.value for f in noisy_cv.features if f.value is not None]

    assert np.mean(clock_values) < 0.2
    assert np.mean(noisy_values) > 0.6


def test_empty_windows_produce_no_features_rather_than_zeros(store, target, sensor):
    times = list(np.arange(0.0, 500.0, 20.0)) + list(np.arange(1800.0, 2300.0, 20.0))
    observations = _ingest_times(store, target, sensor, times)
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=600.0))
    rate = bundle.get("latency", "event_rate")
    starts = {f.window_start for f in rate.features}
    assert 600.0 not in starts and 1200.0 not in starts
    assert 0.0 in starts and 1800.0 in starts


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------


def _series(store, target, sensor, values_per_window, window_s=600.0):
    times: list[float] = []
    values: list[float] = []
    for index, level in enumerate(values_per_window):
        base = index * window_s
        for k in range(12):
            times.append(base + k * (window_s / 12))
            values.append(level)
    observations = _ingest_times(store, target, sensor, times, values)
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=window_s))
    return bundle.get("latency", "value_mean")


def test_historical_baseline_records_its_fitting_window(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 20)
    baseline = fit_historical(store, series, fit_fraction=0.5)
    assert baseline is not None
    assert baseline.baseline_kind is BaselineKind.HISTORICAL
    assert baseline.n_features_used == 10
    assert baseline.provenance.parameters["fit_fraction"] == 0.5
    assert "median(trimmed)" in baseline.tolerance_rule


def test_baseline_detects_its_own_contamination(store, target, sensor):
    rng = np.random.default_rng(11)
    levels = list(100.0 + rng.normal(0, 3, 10)) + list(400.0 + rng.normal(0, 3, 6)) \
        + list(100.0 + rng.normal(0, 3, 4))
    series = _series(store, target, sensor, levels)
    baseline = fit_historical(store, series, fit_fraction=1.0)
    assert baseline is not None
    assert baseline.contamination.suspected_contaminated
    assert baseline.contamination.robust_vs_classical_shift > 0.5
    assert any("supposed to detect" in note for note in baseline.contamination.notes)


def test_clean_baseline_is_not_flagged(store, target, sensor):
    rng = np.random.default_rng(4)
    series = _series(store, target, sensor, list(100.0 + rng.normal(0, 3, 20)))
    baseline = fit_historical(store, series, fit_fraction=1.0)
    assert baseline is not None
    assert not baseline.contamination.suspected_contaminated


def test_rolling_baseline_excludes_the_point_it_judges(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 20)
    baseline = fit_rolling(store, series, at_index=10, config=BaselineConfig(rolling_lookback=6))
    assert baseline is not None
    judged_window = series.features[10].window_start
    used = {store.get(ref.id).window_start for ref in baseline.provenance.inputs}
    assert judged_window not in used


def test_contextual_baselines_are_fitted_per_key(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 40, window_s=3600.0)
    baselines = fit_contextual(store, series, hour_of_day_bucket)
    assert baselines
    assert all(b.context_key is not None for b in baselines.values())
    assert all(b.baseline_kind is BaselineKind.CONTEXTUAL for b in baselines.values())


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------


def test_anomaly_confidence_is_bounded_by_baseline_size(store, target, sensor):
    rng = np.random.default_rng(12)
    levels = list(100.0 + rng.normal(0, 3, 8)) + [400.0]
    series = _series(store, target, sensor, levels)
    baseline = fit_historical(store, series, fit_fraction=8 / 9)
    patterns = anomaly_mod.detect(store, series, baseline, AnomalyConfig(z_threshold=3.0))
    assert patterns
    for pattern in patterns:
        assert pattern.uncertainty.confidence <= 1.0 - 1.0 / (baseline.n_features_used + 1)
        assert "empirical exceedance" in pattern.uncertainty.basis
        assert pattern.detection.limitations


def test_anomaly_inherits_the_baselines_contamination_caveat(store, target, sensor):
    rng = np.random.default_rng(13)
    levels = list(100.0 + rng.normal(0, 3, 6)) + list(400.0 + rng.normal(0, 3, 4)) \
        + list(100.0 + rng.normal(0, 3, 6)) + [900.0]
    series = _series(store, target, sensor, levels)
    baseline = fit_historical(store, series, fit_fraction=0.6)
    patterns = anomaly_mod.detect(store, series, baseline, AnomalyConfig(z_threshold=2.0))
    if baseline.contamination.suspected_contaminated and patterns:
        assert any("contamination" in c for c in patterns[0].uncertainty.caveats)


def test_periodicity_requires_spectral_and_interval_agreement(store, target, sensor):
    """A Poisson stream has spectral peaks; the interval test refuses them."""
    rng = np.random.default_rng(5)
    observations = _ingest_times(store, target, sensor, poisson_times(0, 7200, 1 / 30, rng))
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=600.0))
    patterns = periodicity_mod.detect_periodicity(
        store,
        bundle.get("latency", "spectral_peak_ratio"),
        bundle.get("latency", "spectral_period_s"),
        bundle.get("latency", "iei_cv"),
        PeriodicityConfig(),
    )
    assert not patterns


def test_periodicity_is_found_in_a_clock(store, target, sensor):
    rng = np.random.default_rng(6)
    observations = _ingest_times(store, target, sensor, periodic_times(0, 7200, 60.0, 2.0, rng))
    bundle = extract(store, observations, target.id, FeatureConfig(window_s=600.0))
    patterns = periodicity_mod.detect_periodicity(
        store,
        bundle.get("latency", "spectral_peak_ratio"),
        bundle.get("latency", "spectral_period_s"),
        bundle.get("latency", "iei_cv"),
        PeriodicityConfig(),
    )
    assert patterns
    assert patterns[0].pattern_type is PatternType.PERIODICITY
    assert patterns[0].measurements["period_s"] == pytest.approx(60.0, rel=0.2)


# --------------------------------------------------------------------------
# change points
# --------------------------------------------------------------------------


def test_changepoint_is_found_at_a_planted_step(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 10 + [200.0] * 10)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))
    assert changepoints
    assert changepoints[0].time == pytest.approx(6000.0, abs=600.0)
    assert changepoints[0].direction == "INCREASE"
    assert changepoints[0].time_uncertainty_s == 600.0


def test_no_changepoint_in_a_stationary_series(store, target, sensor):
    rng = np.random.default_rng(7)
    series = _series(store, target, sensor, list(100.0 + rng.normal(0, 2, 24)))
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=199))
    assert len(changepoints) <= 1  # permutation alpha admits the occasional one


def test_changepoint_confidence_is_a_permutation_pvalue(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 10 + [300.0] * 10)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))
    assert changepoints
    assert "permutation p" in changepoints[0].uncertainty.basis
    assert changepoints[0].uncertainty.confidence <= 1.0 - 1 / 100


def test_changepoint_detection_is_deterministic(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 10 + [200.0] * 10)
    config = ChangePointConfig(n_permutations=99, seed=42)
    first = detect_changepoints(store, series, config)
    second = detect_changepoints(store, series, config)
    assert [c.id for c in first] == [c.id for c in second]


# --------------------------------------------------------------------------
# state engine
# --------------------------------------------------------------------------


def test_state_engine_refuses_without_any_o1_evidence(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 10)
    result = estimate(store, {"value_mean": series}, [], [], target.id)
    assert not result.states
    assert result.unknown is not None
    assert result.unknown.code.value == "INSUFFICIENT_DATA"
    assert result.unknown.resolved_by


def test_state_engine_declines_when_regimes_are_not_separable(store, target, sensor):
    """Raising the margin above what the data supports must yield UNKNOWN, not a guess.

    The threshold is derived from the run rather than guessed: the states are
    estimated once permissively, the largest achieved margin is read off, and
    the estimation is repeated with a margin just above it.  Every span must
    then be declined.
    """
    rng = np.random.default_rng(21)
    levels = list(100.0 + rng.normal(0, 2, 5)) + list(150.0 + rng.normal(0, 2, 5)) + \
        list(125.0 + rng.normal(0, 2, 5))
    series = _series(store, target, sensor, levels)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))

    permissive = estimate(
        store, {"value_mean": series}, changepoints, [], target.id,
        StateConfig(
            merge_threshold=0.5,
            discrimination_margin=0.0,
            state_features=("value_mean",),
        ),
    )
    assert permissive.states
    achieved = max(s.identifiability.discriminating_power for s in permissive.states)

    strict = estimate(
        store, {"value_mean": series}, changepoints, [], target.id,
        StateConfig(
            merge_threshold=0.5,
            discrimination_margin=achieved + 0.01,
            state_features=("value_mean",),
        ),
    )
    multi_candidate = [s for s in strict.states if len(s.candidates) > 1]
    assert multi_candidate, "the scenario must produce at least two regimes"
    for state in multi_candidate:
        assert state.label == UNKNOWN_LABEL
        assert state.unknown is not None
        assert state.unknown.code.value == "AMBIGUOUS"
        assert state.identifiability.status.value == "NON_IDENTIFIABLE"
        assert state.competing_interpretations
        assert state.unknown.resolved_by


def test_a_regime_defined_by_one_span_gives_that_span_no_confidence(store, target, sensor):
    """A span matched to a regime it alone defines is a tautology, not a finding."""
    series = _series(store, target, sensor, [100.0] * 8 + [500.0] * 8)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))
    result = estimate(
        store, {"value_mean": series}, changepoints, [], target.id,
        StateConfig(merge_threshold=0.5, state_features=("value_mean",)),
    )
    definitional = [
        s
        for s in result.states
        if any(
            c.distance == 0.0 and store.get(c.regime_id).n_members == 1
            for c in s.candidates[:1]
        )
    ]
    assert definitional
    for state in definitional:
        assert state.uncertainty.confidence == 0.0
        assert "definitional" in state.uncertainty.basis


def test_state_labels_are_never_ground_truth(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 10 + [200.0] * 10)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))
    result = estimate(
        store, {"value_mean": series}, changepoints, [], target.id,
        StateConfig(merge_threshold=0.5, state_features=("value_mean",)),
    )
    for state in result.states:
        assert state.is_ground_truth is False
        assert state.label.startswith(("REGIME_", UNKNOWN_LABEL))
        assert state.candidates


def test_transitions_are_no_stronger_than_the_states_they_join(store, target, sensor):
    series = _series(store, target, sensor, [100.0] * 8 + [300.0] * 8)
    changepoints = detect_changepoints(store, series, ChangePointConfig(n_permutations=99))
    result = estimate(
        store, {"value_mean": series}, changepoints, [], target.id,
        StateConfig(merge_threshold=0.5, state_features=("value_mean",)),
    )
    for transition in result.transitions:
        left = store.get(transition.from_state_id)
        right = store.get(transition.to_state_id)
        assert transition.uncertainty.confidence <= min(
            left.uncertainty.confidence, right.uncertainty.confidence
        ) + 1e-9
