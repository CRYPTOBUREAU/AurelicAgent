"""Feature extraction: observations -> derived measurements (O0D).

Windows are tumbling and aligned to an absolute grid (``floor(t/W)*W``) so
that two runs over overlapping data cut the timeline identically and produce
identical feature ids.

Every feature cites the individual observations in its window as provenance
inputs.  That is expensive — a 60-observation window produces 60 edges per
feature — and it is the reason self-audit question 2 ("can every feature be
traced to its observations?") can be answered mechanically rather than
argued.  The cost is discussed in docs/limitations.md.

Discretisation parameters (value range, inter-event-interval breakpoints) are
fitted **once over the whole analysed span** and recorded in provenance.  This
is a deliberate, declared piece of look-ahead: per-window binning would make
entropy and motif features incomparable across windows, which is worse.  It
does mean a window's feature values depend weakly on data outside the window,
and that dependence is itself a documented limitation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..models import (
    Assumption,
    Feature,
    FeatureFamily,
    FeatureSeries,
    Observation,
    Provenance,
    Unknown,
    UnknownCode,
)
from ..provenance import ArtifactStore
from . import numeric as num

METHOD = "features.extract"
METHOD_VERSION = "1.1.0"


@dataclass
class FeatureConfig:
    """Feature-extraction parameters; part of the reproducibility contract."""

    window_s: float = 600.0
    value_bins: int = 12
    spectral_bins: int = 64
    motif_length: int = 3
    min_observations: int = 6
    burst_factor: float = 0.5
    min_period_s: float = 10.0
    max_period_s: float = 3600.0
    #: features to emit; restricting this changes ids, so it is recorded
    enabled_families: tuple[str, ...] = (
        "TEMPORAL",
        "STATISTICAL",
        "RECURRENCE",
        "DRIFT",
        "RELATIONAL",
    )
    #: half-width of the coincidence window used by the synchrony feature
    synchrony_tolerance_s: float = 3.0

    def as_dict(self) -> dict[str, object]:
        return {
            "window_s": self.window_s,
            "value_bins": self.value_bins,
            "spectral_bins": self.spectral_bins,
            "motif_length": self.motif_length,
            "min_observations": self.min_observations,
            "burst_factor": self.burst_factor,
            "min_period_s": self.min_period_s,
            "max_period_s": self.max_period_s,
            "enabled_families": list(self.enabled_families),
            "synchrony_tolerance_s": self.synchrony_tolerance_s,
        }


@dataclass
class ChannelDiscretization:
    """Global binning parameters for one channel."""

    value_range: tuple[float, float]
    iei_breakpoints: list[float]

    def as_dict(self) -> dict[str, object]:
        return {
            "value_range": list(self.value_range),
            "iei_breakpoints": list(self.iei_breakpoints),
        }


@dataclass
class FeatureBundle:
    """All features produced by one extraction run, indexed for convenience."""

    features: list[Feature] = field(default_factory=list)
    series: dict[tuple[str, str], FeatureSeries] = field(default_factory=dict)
    discretization: dict[str, ChannelDiscretization] = field(default_factory=dict)
    windows: list[tuple[float, float]] = field(default_factory=list)

    def get(self, channel: str, name: str) -> FeatureSeries | None:
        return self.series.get((channel, name))

    def names(self) -> list[str]:
        return sorted({name for _, name in self.series})

    def channels(self) -> list[str]:
        return sorted({channel for channel, _ in self.series})


ASSUMPTIONS = [
    Assumption(
        name="window_alignment",
        statement="Windows are tumbling and aligned to an absolute grid; no window overlaps.",
        violated_if="behavior of interest is shorter than one window or straddles a boundary",
    ),
    Assumption(
        name="global_discretization",
        statement=(
            "Value bins and inter-event-interval breakpoints are fitted over the "
            "whole analysed span, not per window."
        ),
        violated_if="the analysed span is extended, which changes historical feature values",
    ),
    Assumption(
        name="absence_is_not_evidence",
        statement="An empty window means no observations, not zero activity.",
        violated_if="the sensor is known to guarantee delivery",
    ),
]


def _windows(observations: list[Observation], window_s: float) -> list[tuple[float, float]]:
    times = [o.timestamp for o in observations]
    if not times:
        return []
    start = math.floor(min(times) / window_s) * window_s
    end = math.floor(max(times) / window_s) * window_s + window_s
    out = []
    t = start
    while t < end:
        out.append((t, t + window_s))
        t += window_s
    return out


def _discretize(observations: list[Observation], channel: str) -> ChannelDiscretization:
    values = np.asarray(
        [o.value for o in observations if o.channel == channel and o.value is not None],
        dtype=float,
    )
    if values.size:
        value_range = (float(values.min()), float(values.max()))
    else:
        value_range = (0.0, 1.0)

    times = sorted(o.timestamp for o in observations if o.channel == channel)
    ieis = np.diff(np.asarray(times, dtype=float)) if len(times) > 1 else np.asarray([])
    if ieis.size >= 3:
        breakpoints = [float(np.quantile(ieis, 1 / 3)), float(np.quantile(ieis, 2 / 3))]
    else:
        breakpoints = [0.0, 0.0]
    return ChannelDiscretization(value_range=value_range, iei_breakpoints=breakpoints)


def _provenance(
    store: ArtifactStore,
    config: FeatureConfig,
    disc: ChannelDiscretization,
    inputs: list[Observation],
    extra: dict[str, object] | None = None,
) -> Provenance:
    params: dict[str, object] = {"config": config.as_dict(), "discretization": disc.as_dict()}
    if extra:
        params.update(extra)
    return Provenance(
        method=METHOD,
        method_version=METHOD_VERSION,
        parameters=params,
        inputs=[o.ref(role="observation") for o in inputs],
        assumptions=ASSUMPTIONS,
        run_id=store.run_id,
    )


def _emit(
    store: ArtifactStore,
    target_id: str,
    name: str,
    family: FeatureFamily,
    channel: str,
    window: tuple[float, float],
    value: float | None,
    unit: str | None,
    definition: str,
    inputs: list[Observation],
    provenance: Provenance,
    unknown: Unknown | None = None,
) -> Feature:
    feature = Feature(
        provenance=provenance,
        target_id=target_id,
        name=name,
        family=family,
        channel=channel,
        window_start=window[0],
        window_end=window[1],
        value=None if value is None or not math.isfinite(value) else float(value),
        unit=unit,
        n_observations=len(inputs),
        definition=definition,
        unknown=unknown
        or (
            Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement=f"{name} not computable for this window",
                blocking_factors=[f"n_observations={len(inputs)}"],
                resolved_by=["more observations in the window", "a wider window"],
            )
            if value is None or not math.isfinite(value)
            else None
        ),
    )
    store.put(feature)
    return feature


def extract(
    store: ArtifactStore,
    observations: list[Observation],
    target_id: str,
    config: FeatureConfig | None = None,
) -> FeatureBundle:
    """Extract the O0D feature layer from an O0 observation set."""
    config = config or FeatureConfig()
    bundle = FeatureBundle()
    if not observations:
        return bundle

    observations = sorted(observations, key=lambda o: (o.timestamp, o.id))
    channels = sorted({o.channel for o in observations})
    bundle.windows = _windows(observations, config.window_s)
    for channel in channels:
        bundle.discretization[channel] = _discretize(observations, channel)

    collected: dict[tuple[str, str], list[Feature]] = {}

    def add(feature: Feature) -> None:
        collected.setdefault((feature.channel, feature.name), []).append(feature)
        bundle.features.append(feature)

    for channel in channels:
        disc = bundle.discretization[channel]
        chan_obs = [o for o in observations if o.channel == channel]
        previous_hist: np.ndarray | None = None
        previous_obs: list[Observation] = []

        for window in bundle.windows:
            w0, w1 = window
            in_window = [o for o in chan_obs if w0 <= o.timestamp < w1]
            if not in_window:
                # An empty window is emitted as *nothing*, not as a row of
                # zeros.  The ``absence_is_not_evidence`` assumption says an
                # empty window means no observations, not no activity; a
                # zero-valued feature would smuggle the opposite claim into the
                # O0D layer, where the epistemic rules cannot catch it because
                # arithmetic is allowed to say anything.  The cost is that
                # feature series have holes wherever coverage does.
                continue
            prov = _provenance(store, config, disc, in_window)
            enough = len(in_window) >= config.min_observations

            times = np.asarray([o.timestamp for o in in_window], dtype=float)
            values = np.asarray(
                [o.value for o in in_window if o.value is not None], dtype=float
            )
            ieis = np.diff(times) if times.size > 1 else np.asarray([])

            # -- temporal --------------------------------------------------
            if "TEMPORAL" in config.enabled_families:
                add(_emit(store, target_id, "event_count", FeatureFamily.TEMPORAL, channel,
                          window, float(len(in_window)), "events",
                          "number of observations in the window", in_window, prov))
                add(_emit(store, target_id, "event_rate", FeatureFamily.TEMPORAL, channel,
                          window, len(in_window) / config.window_s, "events/s",
                          "event_count / window_s", in_window, prov))
                add(_emit(store, target_id, "mean_iei", FeatureFamily.TEMPORAL, channel,
                          window, num.mean(ieis) if enough else None, "s",
                          "mean inter-event interval", in_window, prov))
                add(_emit(store, target_id, "iei_jitter_s", FeatureFamily.TEMPORAL, channel,
                          window, num.std(ieis) if enough else None, "s",
                          "standard deviation of inter-event intervals", in_window, prov))
                add(_emit(store, target_id, "iei_cv", FeatureFamily.TEMPORAL, channel,
                          window, num.coefficient_of_variation(ieis) if enough else None, None,
                          "sd/mean of inter-event intervals (1.0 ~ Poisson, 0 ~ clock)",
                          in_window, prov))

                burst = None
                if enough and ieis.size:
                    med = float(np.median(ieis))
                    burst = float((ieis < config.burst_factor * med).mean()) if med > 0 else None
                add(_emit(store, target_id, "burst_density", FeatureFamily.TEMPORAL, channel,
                          window, burst, None,
                          f"fraction of intervals shorter than {config.burst_factor}x the "
                          "window median interval", in_window, prov))

                period, ratio = (None, 0.0)
                if enough:
                    bin_width = config.window_s / config.spectral_bins
                    counts, _ = np.histogram(times, bins=config.spectral_bins, range=(w0, w1))
                    period, ratio = num.spectral_peak(
                        counts.astype(float), bin_width, config.min_period_s, config.max_period_s
                    )
                add(_emit(store, target_id, "spectral_period_s", FeatureFamily.TEMPORAL, channel,
                          window, period, "s",
                          "period of the largest non-DC peak of the binned count spectrum",
                          in_window, prov))
                add(_emit(store, target_id, "spectral_peak_ratio", FeatureFamily.TEMPORAL, channel,
                          window, ratio if enough else None, None,
                          "peak power / total non-DC power", in_window, prov))

            # -- statistical -----------------------------------------------
            if "STATISTICAL" in config.enabled_families:
                have_values = values.size >= config.min_observations
                hist = (
                    num.histogram(values, config.value_bins, disc.value_range)
                    if have_values
                    else None
                )
                add(_emit(store, target_id, "value_mean", FeatureFamily.STATISTICAL, channel,
                          window, num.mean(values) if have_values else None, None,
                          "arithmetic mean of observed values", in_window, prov))
                add(_emit(store, target_id, "value_std", FeatureFamily.STATISTICAL, channel,
                          window, num.std(values) if have_values else None, None,
                          "sample standard deviation of observed values", in_window, prov))
                add(_emit(store, target_id, "value_median", FeatureFamily.STATISTICAL, channel,
                          window, num.median(values) if have_values else None, None,
                          "median of observed values", in_window, prov))
                add(_emit(store, target_id, "value_q25", FeatureFamily.STATISTICAL, channel,
                          window, num.quantile(values, 0.25) if have_values else None, None,
                          "25th percentile of observed values", in_window, prov))
                add(_emit(store, target_id, "value_q75", FeatureFamily.STATISTICAL, channel,
                          window, num.quantile(values, 0.75) if have_values else None, None,
                          "75th percentile of observed values", in_window, prov))
                add(_emit(store, target_id, "value_entropy_bits", FeatureFamily.STATISTICAL,
                          channel, window,
                          num.shannon_entropy_bits(hist) if hist is not None else None, "bits",
                          f"Shannon entropy of a {config.value_bins}-bin histogram over the "
                          "globally fixed value range", in_window, prov))

            # -- recurrence ------------------------------------------------
            if "RECURRENCE" in config.enabled_families:
                motif_count, coverage = (None, None)
                if enough and ieis.size >= config.motif_length * 2:
                    symbols = num.symbolize(ieis, disc.iei_breakpoints)
                    motif_count_i, coverage, _ = num.motif_statistics(
                        symbols, config.motif_length
                    )
                    motif_count = float(motif_count_i)
                add(_emit(store, target_id, "motif_count", FeatureFamily.RECURRENCE, channel,
                          window, motif_count, None,
                          f"distinct repeated {config.motif_length}-grams in the symbolised "
                          "interval sequence", in_window, prov))
                add(_emit(store, target_id, "motif_coverage", FeatureFamily.RECURRENCE, channel,
                          window, coverage, None,
                          "fraction of n-gram positions inside a repeated motif",
                          in_window, prov))
                add(_emit(store, target_id, "recurrence_interval_s", FeatureFamily.RECURRENCE,
                          channel, window,
                          num.median(ieis) if enough else None, "s",
                          "median inter-event interval", in_window, prov))

            # -- drift ------------------------------------------------------
            if "DRIFT" in config.enabled_families:
                drift_value = None
                drift_inputs = in_window
                if previous_hist is not None and values.size >= config.min_observations:
                    current_hist = num.histogram(values, config.value_bins, disc.value_range)
                    drift_value = num.jensen_shannon_divergence(previous_hist, current_hist)
                    drift_inputs = previous_obs + in_window
                drift_prov = _provenance(
                    store, config, disc, drift_inputs,
                    extra={"comparison": "previous_window_histogram"},
                )
                add(_emit(store, target_id, "drift_js", FeatureFamily.DRIFT, channel, window,
                          drift_value, "bits",
                          "Jensen-Shannon divergence between this window's value histogram "
                          "and the previous window's", drift_inputs, drift_prov))
                if values.size >= config.min_observations:
                    previous_hist = num.histogram(values, config.value_bins, disc.value_range)
                    previous_obs = in_window

    # -- relational: pairwise event synchrony ------------------------------
    # Emitted as an O0D measurement per ordered pair, because "how often does a
    # B event land within tolerance of an A event" is arithmetic over two event
    # streams and asserts nothing.  The claim that this constitutes
    # synchronisation is made later, at O1, where it can be compared against
    # what independence would produce.
    if "RELATIONAL" in config.enabled_families and len(channels) > 1:
        tolerance = config.synchrony_tolerance_s
        for left_channel in channels:
            for right_channel in channels:
                if left_channel == right_channel:
                    continue
                left_obs = [o for o in observations if o.channel == left_channel]
                right_obs = [o for o in observations if o.channel == right_channel]
                disc = bundle.discretization[left_channel]
                for window in bundle.windows:
                    w0, w1 = window
                    left_in = [o for o in left_obs if w0 <= o.timestamp < w1]
                    right_in = [o for o in right_obs if w0 <= o.timestamp < w1]
                    if len(left_in) < config.min_observations or not right_in:
                        continue
                    right_times = np.asarray([o.timestamp for o in right_in], dtype=float)
                    matched = sum(
                        1
                        for o in left_in
                        if float(np.min(np.abs(right_times - o.timestamp))) <= tolerance
                    )
                    prov = _provenance(
                        store, config, disc, left_in + right_in,
                        extra={
                            "pair": [left_channel, right_channel],
                            "tolerance_s": tolerance,
                        },
                    )
                    add(
                        _emit(
                            store, target_id, f"synchrony_with_{right_channel}",
                            FeatureFamily.RELATIONAL, left_channel, window,
                            matched / len(left_in), None,
                            f"fraction of {left_channel} events with a {right_channel} "
                            f"event within +/-{tolerance}s",
                            left_in + right_in, prov,
                        )
                    )

    for (channel, name), feats in collected.items():
        bundle.series[(channel, name)] = FeatureSeries(
            target_id=target_id,
            name=name,
            channel=channel,
            features=sorted(feats, key=lambda f: f.window_start),
        )
    return bundle
