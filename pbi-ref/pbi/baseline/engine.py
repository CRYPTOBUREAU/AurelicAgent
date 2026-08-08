"""Baseline engine — what "expected" means, and how it can be wrong.

Three baseline kinds are supported:

``HISTORICAL``  fitted once over a declared prefix of the record
``ROLLING``     fitted over the ``k`` windows preceding each point
``CONTEXTUAL``  fitted per context key (e.g. hour-of-day bucket)

Every baseline is fitted with *robust* estimators (median, MAD) and also
records the *classical* ones (mean, sd).  Their disagreement is the
contamination signal, and it is reported on every baseline whether or not
anything looks wrong.

Baseline contamination is not a hypothetical hazard here, it is the expected
case.  Section "How baselines get contaminated" in docs/methodology.md sets
out the four mechanisms this implementation can and cannot see:

1. *anomalous history*   — the fitting window contains the behavior the
   baseline is supposed to treat as exceptional.  Detectable: the trimmed and
   untrimmed estimates diverge, and ``suspect_fraction`` rises.
2. *regime straddling*   — the fitting window spans a change point, so the
   baseline describes a mixture that never occurred.  Partly detectable: MAD
   inflates and the distribution goes bimodal, but a two-mode split is not
   tested for in the MVP.
3. *rolling self-poisoning* — a rolling baseline absorbs the anomaly it is
   meant to flag, so a slow drift is never anomalous with respect to itself.
   **Not detectable from inside the rolling baseline.**  This implementation
   mitigates it only by excluding the current point from its own fit and by
   also fitting a historical baseline for comparison.
4. *adversarial conditioning* — a process deliberately shifts behavior slowly
   enough to move the baseline.  Indistinguishable from (3) by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..models import (
    Assumption,
    Baseline,
    BaselineKind,
    ContaminationReport,
    DistributionSummary,
    Feature,
    FeatureSeries,
    Provenance,
)
from ..provenance import ArtifactStore
from ..features import numeric as num

METHOD = "baseline.fit"
METHOD_VERSION = "1.0.0"

ASSUMPTIONS = [
    Assumption(
        name="fitting_window_is_representative",
        statement="The fitting window is assumed to contain ordinary behavior.",
        violated_if="the fitting window straddles a regime change or contains the anomaly",
    ),
    Assumption(
        name="unimodality",
        statement="Expected behavior is summarised by one centre and one scale.",
        violated_if="the feature distribution is bimodal",
    ),
]


@dataclass
class BaselineConfig:
    trim_fraction: float = 0.10
    tolerance_k: float = 3.5
    suspect_z: float = 3.0
    suspect_fraction_threshold: float = 0.15
    robust_shift_threshold: float = 1.0
    min_points: int = 5
    rolling_lookback: int = 6

    def as_dict(self) -> dict[str, float | int]:
        return {
            "trim_fraction": self.trim_fraction,
            "tolerance_k": self.tolerance_k,
            "suspect_z": self.suspect_z,
            "suspect_fraction_threshold": self.suspect_fraction_threshold,
            "robust_shift_threshold": self.robust_shift_threshold,
            "min_points": self.min_points,
            "rolling_lookback": self.rolling_lookback,
        }


def _summarize(values: np.ndarray) -> DistributionSummary:
    if values.size == 0:
        return DistributionSummary(n=0)
    return DistributionSummary(
        n=int(values.size),
        mean=num.mean(values),
        std=num.std(values),
        median=num.median(values),
        mad=num.mad(values),
        q05=num.quantile(values, 0.05),
        q25=num.quantile(values, 0.25),
        q75=num.quantile(values, 0.75),
        q95=num.quantile(values, 0.95),
        minimum=float(values.min()),
        maximum=float(values.max()),
    )


def _contamination(values: np.ndarray, config: BaselineConfig) -> ContaminationReport:
    notes: list[str] = []
    if values.size < config.min_points:
        return ContaminationReport(
            method="trimmed-robust-comparison",
            trimmed_fraction=0.0,
            suspect_fraction=0.0,
            robust_vs_classical_shift=0.0,
            suspected_contaminated=False,
            notes=["too few points to assess contamination"],
        )

    centre = num.median(values) or 0.0
    scale = num.mad(values) or 0.0
    if scale <= 0:
        suspect_fraction = 0.0
        notes.append("MAD is zero; contamination screening is uninformative")
    else:
        z = np.abs((values - centre) / scale)
        suspect_fraction = float((z > config.suspect_z).mean())

    classical = num.mean(values)
    shift = 0.0
    if classical is not None and scale > 0:
        shift = abs(classical - centre) / scale

    k = int(np.floor(values.size * config.trim_fraction))
    trimmed_fraction = (2 * k) / values.size if k else 0.0

    suspected = (
        suspect_fraction > config.suspect_fraction_threshold
        or shift > config.robust_shift_threshold
    )
    if suspected:
        notes.append(
            "fitting window contains points the baseline itself would call "
            "exceptional; the resulting expectation may already encode the "
            "behavior it is supposed to detect"
        )
    return ContaminationReport(
        method="trimmed-robust-comparison",
        trimmed_fraction=trimmed_fraction,
        suspect_fraction=suspect_fraction,
        robust_vs_classical_shift=shift,
        suspected_contaminated=suspected,
        notes=notes,
    )


def _trimmed(values: np.ndarray, fraction: float) -> np.ndarray:
    if values.size < 5 or fraction <= 0:
        return values
    k = int(np.floor(values.size * fraction))
    if k == 0:
        return values
    ordered = np.sort(values)
    return ordered[k : values.size - k]


def _build(
    store: ArtifactStore,
    series: FeatureSeries,
    fit_features: list[Feature],
    kind: BaselineKind,
    config: BaselineConfig,
    context_key: str | None,
    extra_params: dict[str, object] | None = None,
) -> Baseline | None:
    usable = [f for f in fit_features if f.value is not None]
    if len(usable) < config.min_points:
        return None

    values = np.asarray([f.value for f in usable], dtype=float)
    contamination = _contamination(values, config)
    trimmed = _trimmed(values, config.trim_fraction)

    centre = num.median(trimmed)
    scale = num.mad(trimmed)
    if scale is None or scale <= 0:
        fallback = num.std(trimmed)
        scale = fallback if fallback and fallback > 0 else 0.0

    tolerance_low = None if centre is None else centre - config.tolerance_k * scale
    tolerance_high = None if centre is None else centre + config.tolerance_k * scale

    params: dict[str, object] = {"config": config.as_dict(), "kind": kind.value}
    if context_key is not None:
        params["context_key"] = context_key
    if extra_params:
        params.update(extra_params)

    baseline = Baseline(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters=params,
            inputs=[f.ref(role="baseline_sample") for f in usable],
            assumptions=ASSUMPTIONS,
            run_id=store.run_id,
        ),
        target_id=series.target_id,
        feature_name=series.name,
        channel=series.channel,
        baseline_kind=kind,
        context_key=context_key,
        fit_window_start=min(f.window_start for f in usable),
        fit_window_end=max(f.window_end for f in usable),
        n_features_used=len(usable),
        distribution=_summarize(values),
        expected=centre,
        tolerance_low=tolerance_low,
        tolerance_high=tolerance_high,
        tolerance_rule=(
            f"median(trimmed) +/- {config.tolerance_k} * MAD(trimmed); "
            f"trim_fraction={config.trim_fraction}"
        ),
        contamination=contamination,
    )
    store.put(baseline)
    return baseline


def fit_historical(
    store: ArtifactStore,
    series: FeatureSeries,
    fit_fraction: float = 0.35,
    config: BaselineConfig | None = None,
) -> Baseline | None:
    """Fit one baseline over a declared prefix of the record.

    ``fit_fraction`` is a policy choice, not a finding, and is the single most
    consequential parameter in the pipeline: it decides what "normal" means.
    It is recorded in the baseline's provenance for exactly that reason.
    """
    config = config or BaselineConfig()
    n = max(config.min_points, int(round(len(series.features) * fit_fraction)))
    return _build(
        store,
        series,
        series.features[:n],
        BaselineKind.HISTORICAL,
        config,
        context_key=None,
        extra_params={"fit_fraction": fit_fraction, "n_windows": n},
    )


def fit_rolling(
    store: ArtifactStore,
    series: FeatureSeries,
    at_index: int,
    config: BaselineConfig | None = None,
) -> Baseline | None:
    """Fit a baseline from the ``k`` windows strictly preceding ``at_index``.

    The point being judged is excluded from its own fit.  That removes the
    crudest form of self-poisoning but not the slow-drift form: a process that
    moves within tolerance every window is never anomalous with respect to a
    rolling baseline, however far it eventually travels.
    """
    config = config or BaselineConfig()
    start = max(0, at_index - config.rolling_lookback)
    window = series.features[start:at_index]
    return _build(
        store,
        series,
        window,
        BaselineKind.ROLLING,
        config,
        context_key=None,
        extra_params={"at_index": at_index, "lookback": config.rolling_lookback},
    )


def fit_contextual(
    store: ArtifactStore,
    series: FeatureSeries,
    context_of: Callable[[Feature], str],
    config: BaselineConfig | None = None,
) -> dict[str, Baseline]:
    """Fit one baseline per context key.

    Contextual baselines trade sample size for homogeneity.  With few windows
    per key the fit becomes noisy, and a noisy baseline widens tolerance and
    hides real deviations — so keys with fewer than ``min_points`` samples are
    not fitted at all rather than fitted badly.
    """
    config = config or BaselineConfig()
    groups: dict[str, list[Feature]] = {}
    for feature in series.features:
        groups.setdefault(context_of(feature), []).append(feature)

    out: dict[str, Baseline] = {}
    for key in sorted(groups):
        baseline = _build(
            store,
            series,
            groups[key],
            BaselineKind.CONTEXTUAL,
            config,
            context_key=key,
            extra_params={"n_in_context": len(groups[key])},
        )
        if baseline is not None:
            out[key] = baseline
    return out


def hour_of_day_bucket(feature: Feature, buckets: int = 4) -> str:
    """Default contextual key: which quarter of the (synthetic) day a window is in."""
    seconds_per_day = 86400.0
    fraction = (feature.window_start % seconds_per_day) / seconds_per_day
    return f"daypart_{int(fraction * buckets)}"
