"""Covariation (O1) and its promotion to a Relationship (O2).

The split between these two objects is the whole point of the module.

``r = 0.87`` is a *measurement* of two feature series.  It belongs at O1 with
the other patterns, and nothing about it is in dispute.

"These two channels are related" is a *claim*.  It belongs at O2, and the act
of promoting to it is where this implementation forces three questions to be
answered on the record: does the association survive control for the other
observed series, is it stable across halves of the window, and could it have
arisen by chance under a permutation null.

Nothing here licenses a causal reading, and :class:`Relationship` has no field
in which one could be stored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import (
    Assumption,
    ConfoundingCheck,
    DetectionRecord,
    FeatureSeries,
    Identifiability,
    IdentifiabilityStatus,
    Pattern,
    PatternType,
    Provenance,
    Relationship,
    RelationshipType,
    Uncertainty,
)
from ..provenance import ArtifactStore
from ..features import numeric as num

COVARIATION_METHOD = "detection.covariation.lagged_pearson"
COVARIATION_VERSION = "1.0.0"
RELATIONSHIP_METHOD = "relationship.promote"
RELATIONSHIP_VERSION = "1.0.0"

COVARIATION_LIMITATIONS = [
    "Pearson correlation measures linear association only; a strong monotone "
    "non-linear dependence can score near zero.",
    "The best lag is selected by scanning, which inflates the reported |r| "
    "relative to a pre-registered lag.",
    "Feature series are autocorrelated, so the effective sample size is "
    "smaller than the number of windows and the permutation null is optimistic.",
    "Two series driven by a common third series correlate without being "
    "related to each other; see the promotion step's confounding check.",
]


@dataclass
class RelationalConfig:
    max_lag_windows: int = 3
    min_points: int = 6
    min_abs_r: float = 0.5
    n_permutations: int = 999
    permutation_seed: int = 20240101
    confound_attenuation_threshold: float = 0.35

    def as_dict(self) -> dict[str, float | int]:
        return {
            "max_lag_windows": self.max_lag_windows,
            "min_points": self.min_points,
            "min_abs_r": self.min_abs_r,
            "n_permutations": self.n_permutations,
            "permutation_seed": self.permutation_seed,
            "confound_attenuation_threshold": self.confound_attenuation_threshold,
        }


def _aligned(a: FeatureSeries, b: FeatureSeries) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Values of two series on the windows where both are defined."""
    b_by_window = {f.window_start: f.value for f in b.features}
    xs: list[float] = []
    ys: list[float] = []
    windows: list[float] = []
    for feature in a.features:
        other = b_by_window.get(feature.window_start)
        if feature.value is None or other is None:
            continue
        xs.append(feature.value)
        ys.append(other)
        windows.append(feature.window_start)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), windows


def _permutation_p(x: np.ndarray, y: np.ndarray, observed: float, config: RelationalConfig) -> float:
    rng = np.random.default_rng(config.permutation_seed)
    count = 0
    for _ in range(config.n_permutations):
        r = num.pearson(x, rng.permutation(y))
        if r is not None and abs(r) >= abs(observed):
            count += 1
    return (count + 1) / (config.n_permutations + 1)


def label_of(series: FeatureSeries) -> str:
    return f"{series.channel}:{series.name}"


def detect_covariation(
    store: ArtifactStore,
    left: FeatureSeries,
    right: FeatureSeries,
    config: RelationalConfig | None = None,
) -> Pattern | None:
    """Measure the strongest lagged linear association between two series."""
    config = config or RelationalConfig()
    x, y, windows = _aligned(left, right)
    if x.size < config.min_points:
        return None

    best = num.lagged_pearson(x, y, config.max_lag_windows)
    if best is None:
        return None
    lag, r = best
    if abs(r) < config.min_abs_r:
        return None

    p_value = _permutation_p(x, y, r, config)
    window_s = left.features[0].window_end - left.features[0].window_start if left.features else 0.0

    inputs = [f.ref(role="left_feature") for f in left.features if f.value is not None]
    inputs += [f.ref(role="right_feature") for f in right.features if f.value is not None]

    pattern = Pattern(
        provenance=Provenance(
            method=COVARIATION_METHOD,
            method_version=COVARIATION_VERSION,
            parameters=config.as_dict(),
            inputs=inputs,
            assumptions=[
                Assumption(
                    name="linear_association",
                    statement="Association between the series is adequately summarised by r.",
                    violated_if="the dependence is non-monotone",
                ),
                Assumption(
                    name="exchangeability_under_null",
                    statement=(
                        "Under the null the windows are exchangeable, so permuting one "
                        "series destroys the association without destroying anything else."
                    ),
                    violated_if="either series is strongly autocorrelated",
                ),
            ],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=float(max(0.0, min(0.95, 1.0 - p_value))),
            basis=(
                f"1 - permutation p ({config.n_permutations} permutations, seed "
                f"{config.permutation_seed}); p={p_value:.4f}. The permutation null "
                "ignores autocorrelation, so this is an upper bound on confidence."
            ),
            calibrated=False,
            caveats=["lag was selected by scanning; |r| is optimistic"],
        ),
        target_id=left.target_id,
        pattern_type=PatternType.COVARIATION,
        channel=f"{left.channel}|{right.channel}",
        feature_name=f"{label_of(left)}~{label_of(right)}",
        window_start=min(windows),
        window_end=max(windows) + window_s,
        description=(
            f"{label_of(left)} covaries with {label_of(right)}: r={r:.3f} at lag "
            f"{lag} window(s) (p={p_value:.4f})"
        ),
        detection=DetectionRecord(
            method=COVARIATION_METHOD,
            method_version=COVARIATION_VERSION,
            parameters=config.as_dict(),
            statistic=float(r),
            statistic_name="pearson_r_at_best_lag",
            threshold=config.min_abs_r,
            limitations=COVARIATION_LIMITATIONS,
        ),
        measurements={
            "r": float(r),
            "lag_windows": float(lag),
            "lag_s": float(lag * window_s),
            "p_permutation": float(p_value),
            "n_points": float(x.size),
            "left": label_of(left),
            "right": label_of(right),
        },
    )
    store.put(pattern)
    return pattern


SYNCHRONY_METHOD = "detection.synchrony.coincidence_ratio"
SYNCHRONY_VERSION = "1.0.0"

SYNCHRONY_LIMITATIONS = [
    "The independence expectation is a Poisson approximation, "
    "1 - exp(-2*tolerance*rate); a regular process departs from it even when "
    "the two streams are wholly unrelated.",
    "Two independent processes with near-equal periods drift slowly through "
    "phase and produce long runs of apparent coincidence; the promotion step "
    "checks for this explicitly and it remains the dominant false positive.",
    "Coincidence within a tolerance window says nothing about direction.",
    "A shared observation pipeline (batching, buffering, a common clock) "
    "produces synchrony in the record that is absent in the target.",
]


def detect_synchrony(
    store: ArtifactStore,
    synchrony_series: FeatureSeries,
    right_rate_series: FeatureSeries,
    tolerance_s: float,
    config: RelationalConfig | None = None,
    min_ratio: float = 1.6,
) -> Pattern | None:
    """Claim SYNCHRONY where coincidence exceeds the independence expectation.

    The observed coincidence fraction is compared window by window with what
    two independent streams would produce at the right-hand channel's observed
    rate.  The output is a ratio, and a ratio above 1 is a measurement, not yet
    a relationship — that step is :func:`promote_synchronization`.
    """
    config = config or RelationalConfig()
    rate_by_window = {f.window_start: f.value for f in right_rate_series.features}

    # Per window, not pooled.  Two independent streams at near-equal periods
    # average out to no excess over a long record while spending individual
    # windows locked together — pooling first would hide exactly the effect
    # the coincidence hazard is about.
    per_window: list[tuple[float, float, float]] = []  # (ratio, observed, expected)
    inputs = []
    for feature in synchrony_series.features:
        rate = rate_by_window.get(feature.window_start)
        if feature.value is None or rate is None or rate <= 0:
            continue
        expected_w = 1.0 - float(np.exp(-2.0 * tolerance_s * rate))
        if expected_w <= 1e-9:
            continue
        per_window.append((feature.value / expected_w, feature.value, expected_w))
        inputs.append(feature)

    if len(per_window) < config.min_points:
        return None

    elevated = [entry for entry in per_window if entry[0] >= min_ratio]
    if len(elevated) < 2:
        return None

    ratio = float(np.mean([entry[0] for entry in elevated]))
    mean_observed = float(np.mean([entry[1] for entry in elevated]))
    mean_expected = float(np.mean([entry[2] for entry in elevated]))
    elevated_fraction = len(elevated) / len(per_window)
    pooled_ratio = float(
        np.mean([entry[1] for entry in per_window])
        / max(np.mean([entry[2] for entry in per_window]), 1e-9)
    )

    right_channel = synchrony_series.name.replace("synchrony_with_", "")
    confidence = float(min(0.85, 1.0 - 1.0 / max(ratio, 1.0 + 1e-9)))
    pattern = Pattern(
        provenance=Provenance(
            method=SYNCHRONY_METHOD,
            method_version=SYNCHRONY_VERSION,
            parameters={
                **config.as_dict(),
                "tolerance_s": tolerance_s,
                "min_ratio": min_ratio,
            },
            inputs=[f.ref(role="synchrony_measurement") for f in inputs]
            + [
                f.ref(role="right_channel_rate")
                for f in right_rate_series.features
                if f.value is not None
            ],
            assumptions=[
                Assumption(
                    name="poisson_independence_baseline",
                    statement=(
                        "Under independence, coincidence within the tolerance follows "
                        "1 - exp(-2*tolerance*rate)."
                    ),
                    violated_if="either stream is periodic rather than memoryless",
                )
            ],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=confidence,
            basis=(
                f"coincidence ratio {ratio:.2f} against a Poisson independence "
                f"expectation of {mean_expected:.3f}; mapped to confidence by "
                "1 - 1/ratio and capped at 0.85. The Poisson baseline is wrong for "
                "periodic streams, which inflates this number."
            ),
            calibrated=False,
            caveats=["the independence baseline assumes memoryless arrivals"],
        ),
        target_id=synchrony_series.target_id,
        pattern_type=PatternType.SYNCHRONY,
        channel=f"{synchrony_series.channel}|{right_channel}",
        feature_name=synchrony_series.name,
        window_start=min(f.window_start for f in inputs),
        window_end=max(f.window_end for f in inputs),
        description=(
            f"in {len(elevated)}/{len(per_window)} windows, "
            f"{synchrony_series.channel} events coincide with {right_channel} events "
            f"{mean_observed:.1%} of the time, {ratio:.1f}x the "
            f"{mean_expected:.1%} expected under independence "
            f"(pooled over all windows the excess is only {pooled_ratio:.1f}x)"
        ),
        detection=DetectionRecord(
            method=SYNCHRONY_METHOD,
            method_version=SYNCHRONY_VERSION,
            parameters={"tolerance_s": tolerance_s, "min_ratio": min_ratio},
            statistic=ratio,
            statistic_name="coincidence_ratio",
            threshold=min_ratio,
            limitations=SYNCHRONY_LIMITATIONS,
        ),
        measurements={
            "coincidence_ratio": ratio,
            "pooled_coincidence_ratio": pooled_ratio,
            "elevated_window_fraction": elevated_fraction,
            "observed_fraction": mean_observed,
            "expected_fraction": mean_expected,
            "tolerance_s": tolerance_s,
            "left": synchrony_series.channel,
            "right": right_channel,
        },
    )
    store.put(pattern)
    return pattern


def promote_synchronization(
    store: ArtifactStore,
    synchrony: Pattern,
    left_period: float | None,
    right_period: float | None,
    period_proximity: float = 0.15,
) -> Relationship:
    """Promote a coincidence excess to a synchronisation claim — or refuse to.

    The coincidence hazard has a signature this step can actually check: two
    *independently periodic* streams whose periods are close drift through
    phase and spend long stretches aligned.  When both channels are periodic
    with periods within ``period_proximity``, the excess coincidence is
    attributed to period proximity and the relationship is marked
    ``CONFOUNDED`` with its confidence heavily discounted.

    This does not prove the streams are independent.  It states that the
    observations do not distinguish synchronisation from period proximity,
    which is the true epistemic situation.
    """
    ratio = float(synchrony.measurements["coincidence_ratio"])  # type: ignore[arg-type]
    coincidence_explicable = (
        left_period is not None
        and right_period is not None
        and left_period > 0
        and abs(left_period - right_period) / left_period <= period_proximity
    )

    if coincidence_explicable:
        status = IdentifiabilityStatus.CONFOUNDED
        reason = (
            f"both channels are independently periodic with periods "
            f"{left_period:.1f}s and {right_period:.1f}s, within "
            f"{period_proximity:.0%} of each other. Two unrelated processes at "
            "near-equal periods drift through phase and produce exactly this "
            "excess. The observations do not distinguish synchronisation from "
            "period proximity."
        )
        confidence = float((synchrony.uncertainty.confidence if synchrony.uncertainty else 0.0) * 0.25)
    else:
        status = IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE
        reason = (
            "the coincidence excess is not explained by period proximity; a "
            "shared driver and a shared observation pipeline both remain "
            "untested alternatives"
        )
        confidence = float(synchrony.uncertainty.confidence if synchrony.uncertainty else 0.0)

    relationship = Relationship(
        provenance=Provenance(
            method="relationship.promote_synchronization",
            method_version="1.0.0",
            parameters={
                "left_period_s": left_period,
                "right_period_s": right_period,
                "period_proximity": period_proximity,
            },
            inputs=[synchrony.ref(role="synchrony_pattern")],
            assumptions=[
                Assumption(
                    name="periods_are_stable",
                    statement="Each channel's detected period holds across the window.",
                    violated_if="either process retimes mid-window",
                )
            ],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=confidence,
            basis=(
                f"synchrony pattern confidence discounted "
                f"{'0.25x for period proximity' if coincidence_explicable else 'not at all'}"
            ),
            calibrated=False,
            caveats=["coincidence and dependence are not separable from these observations"],
        ),
        target_id=synchrony.target_id,
        relationship_type=RelationshipType.SYNCHRONIZATION,
        left=str(synchrony.measurements.get("left")),
        right=str(synchrony.measurements.get("right")),
        coefficient=ratio,
        lag_s=0.0,
        n_points=0,
        stability=[],
        confounding=ConfoundingCheck(
            candidates_tested=["period_proximity"],
            partialled_r={},
            largest_attenuation=0.75 if coincidence_explicable else 0.0,
            confounding_plausible=coincidence_explicable,
            note=(
                "near-equal independent periods are sufficient to produce this "
                "coincidence excess"
                if coincidence_explicable
                else "period proximity does not explain the excess"
            ),
        ),
        identifiability=Identifiability(
            status=status,
            discriminating_power=0.0 if coincidence_explicable else 0.4,
            candidates_considered=["synchronisation", "period proximity", "shared driver"],
            confounders_present=["period_proximity"] if coincidence_explicable else [],
            reason=reason,
        ),
    )
    store.put(relationship)
    return relationship


def promote_to_relationship(
    store: ArtifactStore,
    covariation: Pattern,
    left: FeatureSeries,
    right: FeatureSeries,
    controls: dict[str, FeatureSeries] | None = None,
    config: RelationalConfig | None = None,
) -> Relationship:
    """Promote a measured covariation to a relationship claim, with controls.

    The confounding check is the reason this promotion exists.  Each control
    series is linearly partialled out of both sides; the largest resulting
    attenuation is recorded.  A large attenuation does not prove confounding
    and a small one does not rule it out — unmeasured confounders are outside
    the reach of any procedure that only sees the measured series — so the
    output is ``confounding_plausible``, never ``confounded``.
    """
    config = config or RelationalConfig()
    controls = controls or {}
    x, y, _ = _aligned(left, right)
    r = float(covariation.measurements["r"])  # type: ignore[arg-type]
    lag_s = float(covariation.measurements.get("lag_s") or 0.0)  # type: ignore[arg-type]

    partialled: dict[str, float] = {}
    for name, control in controls.items():
        if label_of(control) in (label_of(left), label_of(right)):
            continue
        cx, _, _ = _aligned(left, control)
        _, cy, _ = _aligned(right, control)
        z_by_window = {f.window_start: f.value for f in control.features}
        zs = [
            z_by_window.get(f.window_start)
            for f in left.features
            if f.value is not None and z_by_window.get(f.window_start) is not None
        ]
        if len(zs) != x.size or x.size < 4:
            continue
        pr = num.partial_correlation(x, y, np.asarray(zs, dtype=float))
        if pr is not None:
            partialled[name] = float(pr)

    attenuation = 0.0
    if partialled and abs(r) > 1e-9:
        attenuation = float(max(0.0, 1.0 - min(abs(v) for v in partialled.values()) / abs(r)))

    # split-half stability
    stability: list[float] = []
    if x.size >= 8:
        half = x.size // 2
        for lo, hi in ((0, half), (half, x.size)):
            part = num.pearson(x[lo:hi], y[lo:hi])
            if part is not None:
                stability.append(float(part))

    confounding_plausible = attenuation >= config.confound_attenuation_threshold
    unstable = len(stability) == 2 and (
        stability[0] * stability[1] < 0
        or abs(stability[0] - stability[1]) > 0.6
    )

    if confounding_plausible:
        status = IdentifiabilityStatus.CONFOUNDED
        reason = (
            f"controlling for {min(partialled, key=lambda k: abs(partialled[k]))} "
            f"attenuates |r| by {attenuation:.0%}; the association between these two "
            "series is not separable from the control with the observations available"
        )
    elif unstable:
        status = IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE
        reason = (
            f"association is unstable across halves of the window ({stability}); "
            "a single r over the whole span overstates its consistency"
        )
    else:
        status = IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE
        reason = (
            "association survives control for every measured series, which does "
            "not address unmeasured confounders; direction of dependence is not "
            "identifiable from passive observation"
        )

    confidence = float(covariation.uncertainty.confidence if covariation.uncertainty else 0.0)
    if confounding_plausible:
        confidence *= 0.4
    if unstable:
        confidence *= 0.6

    relationship = Relationship(
        provenance=Provenance(
            method=RELATIONSHIP_METHOD,
            method_version=RELATIONSHIP_VERSION,
            parameters={
                **config.as_dict(),
                "controls_tested": sorted(partialled),
            },
            inputs=[covariation.ref(role="covariation")],
            assumptions=[
                Assumption(
                    name="controls_are_linear",
                    statement="Confounders act linearly and are fully captured by the "
                    "control series supplied.",
                    violated_if="the confounder acts non-linearly or was not measured",
                )
            ],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=confidence,
            basis=(
                f"covariation confidence {covariation.uncertainty.confidence:.3f} "
                f"discounted for confounding ({'yes' if confounding_plausible else 'no'}) "
                f"and instability ({'yes' if unstable else 'no'})"
                if covariation.uncertainty
                else "no covariation confidence available"
            ),
            calibrated=False,
            caveats=["unmeasured confounding cannot be excluded by this procedure"],
        ),
        target_id=covariation.target_id,
        relationship_type=(
            RelationshipType.LAGGED_CORRELATION if abs(lag_s) > 1e-9
            else RelationshipType.CORRELATION
        ),
        left=str(covariation.measurements.get("left")),
        right=str(covariation.measurements.get("right")),
        coefficient=r,
        lag_s=lag_s,
        n_points=int(float(covariation.measurements.get("n_points") or 0)),  # type: ignore[arg-type]
        stability=stability,
        confounding=ConfoundingCheck(
            candidates_tested=sorted(partialled),
            partialled_r=partialled,
            largest_attenuation=attenuation,
            confounding_plausible=confounding_plausible,
            note=(
                "partial correlations computed by linear residualisation; "
                "only measured series were tested"
            ),
        ),
        identifiability=Identifiability(
            status=status,
            discriminating_power=float(max(0.0, 1.0 - attenuation)),
            candidates_considered=["direct association", *sorted(partialled)],
            confounders_present=sorted(k for k, v in partialled.items() if abs(v) < abs(r) * 0.65),
            reason=reason,
        ),
    )
    store.put(relationship)
    return relationship
