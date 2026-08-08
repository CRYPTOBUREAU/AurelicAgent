"""State engine: segments -> regimes (O2) -> states (O3) -> transitions (O3).

The pipeline is deliberately three steps rather than one classifier.

*Segmentation* uses detected change points as boundaries.  If the change-point
detector found nothing, the whole span is one segment — which is a finding, not
a failure.

*Regimes* (O2) are similarity classes over segments in a robust-z feature
space, produced by complete-linkage agglomeration under a distance threshold.
They are labelled ordinally (``REGIME_1``) and never with a name from the
world.  Two segments in the same regime resemble each other; that is the whole
claim.

*States* (O3) attribute a regime to a span.  This is where the estimator is
allowed to decline.  If the nearest and next-nearest regimes are not separated
by ``discrimination_margin``, the state label is ``UNKNOWN`` and the
identifiability record says why.  A forced label would be indistinguishable in
the output from a well-separated one, which is precisely the collapse the
architecture forbids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import (
    Assumption,
    BehavioralRegime,
    BehavioralState,
    ChangePoint,
    FeatureSeries,
    Identifiability,
    IdentifiabilityStatus,
    Pattern,
    Provenance,
    StateCandidate,
    StateTransition,
    Uncertainty,
    Unknown,
    UnknownCode,
)
from ..provenance import ArtifactStore
from ..features import numeric as num

REGIME_METHOD = "state.regime.agglomerative"
REGIME_VERSION = "1.0.0"
STATE_METHOD = "state.assign.nearest_regime"
STATE_VERSION = "1.1.0"
TRANSITION_METHOD = "state.transition"
TRANSITION_VERSION = "1.0.0"

UNKNOWN_LABEL = "UNKNOWN"


@dataclass
class StateConfig:
    """Parameters of state estimation.

    ``discrimination_margin`` is the honesty dial.  At 0.0 every segment gets a
    label; at 1.0 nothing does.  The default of 0.12 was chosen before the
    blind evaluation was run and was not tuned against it — see
    docs/benchmark.md.
    """

    merge_threshold: float = 1.5
    discrimination_margin: float = 0.12
    min_segment_windows: int = 2
    state_features: tuple[str, ...] = (
        "event_rate",
        "iei_cv",
        "value_mean",
        "value_entropy_bits",
        "spectral_peak_ratio",
    )

    def as_dict(self) -> dict[str, object]:
        return {
            "merge_threshold": self.merge_threshold,
            "discrimination_margin": self.discrimination_margin,
            "min_segment_windows": self.min_segment_windows,
            "state_features": list(self.state_features),
        }


@dataclass
class Segment:
    start: float
    end: float
    vector: dict[str, float]
    n_windows: int


@dataclass
class StateResult:
    regimes: list[BehavioralRegime]
    states: list[BehavioralState]
    transitions: list[StateTransition]
    segments: list[Segment]
    unknown: Unknown | None = None


def _segment_boundaries(
    changepoints: list[ChangePoint], window_starts: list[float]
) -> list[float]:
    times = sorted({cp.time for cp in changepoints})
    return [t for t in times if window_starts and window_starts[0] < t < window_starts[-1]]


def _robust_scales(series_map: dict[str, FeatureSeries]) -> dict[str, tuple[float, float]]:
    """Median and MAD per feature, used to put features on a common scale."""
    scales: dict[str, tuple[float, float]] = {}
    for name, series in series_map.items():
        values = [f.value for f in series.features if f.value is not None]
        if not values:
            continue
        centre = num.median(values) or 0.0
        spread = num.mad(values) or 0.0
        if spread <= 0:
            spread = num.std(values) or 1.0
        scales[name] = (float(centre), float(max(spread, 1e-9)))
    return scales


def _build_segments(
    series_map: dict[str, FeatureSeries],
    boundaries: list[float],
    scales: dict[str, tuple[float, float]],
    config: StateConfig,
) -> list[Segment]:
    any_series = next(iter(series_map.values()))
    window_starts = [f.window_start for f in any_series.features]
    window_s = any_series.features[0].window_end - any_series.features[0].window_start
    edges = [window_starts[0], *boundaries, window_starts[-1] + window_s]

    segments: list[Segment] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        vector: dict[str, float] = {}
        n_windows = 0
        for name, series in series_map.items():
            values = [
                f.value
                for f in series.features
                if f.value is not None and lo <= f.window_start < hi
            ]
            if not values:
                continue
            n_windows = max(n_windows, len(values))
            centre, spread = scales.get(name, (0.0, 1.0))
            vector[name] = (float(np.median(values)) - centre) / spread
        if vector and n_windows >= 1:
            segments.append(Segment(start=lo, end=hi, vector=vector, n_windows=n_windows))
    return segments


def _distance(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a) & set(b))
    if not keys:
        return float("inf")
    return float(np.sqrt(sum((a[k] - b[k]) ** 2 for k in keys) / len(keys)))


def _agglomerate(segments: list[Segment], threshold: float) -> list[list[int]]:
    """Complete-linkage agglomeration, deterministic in index order."""
    clusters: list[list[int]] = [[i] for i in range(len(segments))]
    while len(clusters) > 1:
        best: tuple[float, int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                linkage = max(
                    _distance(segments[a].vector, segments[b].vector)
                    for a in clusters[i]
                    for b in clusters[j]
                )
                if best is None or linkage < best[0]:
                    best = (linkage, i, j)
        if best is None or best[0] > threshold:
            break
        _, i, j = best
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)
    return sorted(clusters, key=lambda c: c[0])


def estimate(
    store: ArtifactStore,
    series_map: dict[str, FeatureSeries],
    changepoints: list[ChangePoint],
    patterns: list[Pattern],
    target_id: str,
    config: StateConfig | None = None,
) -> StateResult:
    """Infer regimes, states and transitions for one channel."""
    config = config or StateConfig()
    series_map = {k: v for k, v in series_map.items() if k in config.state_features and v.features}
    if not series_map:
        return StateResult(
            [], [], [], [],
            unknown=Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement="no state features were available for this channel",
                blocking_factors=["feature extraction produced none of the state features"],
                resolved_by=["observations on a channel carrying the state features"],
            ),
        )

    # O2 requires at least one O1 input.  Change points are preferred; failing
    # that, any pattern in the span.  With neither, no regime may be claimed.
    o1_inputs = list(changepoints) or list(patterns)
    if not o1_inputs:
        return StateResult(
            [], [], [], [],
            unknown=Unknown(
                code=UnknownCode.INSUFFICIENT_DATA,
                statement=(
                    "no O1 pattern or change point exists for this span, so no regime "
                    "claim can be grounded"
                ),
                blocking_factors=["detection engine produced no O1 artifacts"],
                resolved_by=[
                    "a detectable pattern in any feature series",
                    "a longer observation window",
                ],
            ),
        )

    scales = _robust_scales(series_map)
    any_series = next(iter(series_map.values()))
    window_starts = [f.window_start for f in any_series.features]
    boundaries = _segment_boundaries(changepoints, window_starts)
    segments = _build_segments(series_map, boundaries, scales, config)
    if not segments:
        return StateResult([], [], [], [], unknown=Unknown(
            code=UnknownCode.INSUFFICIENT_DATA,
            statement="segmentation produced no usable segments",
            blocking_factors=["all feature windows were undefined"],
            resolved_by=["denser observations"],
        ))

    clusters = _agglomerate(segments, config.merge_threshold)

    assumptions = [
        Assumption(
            name="segments_are_homogeneous",
            statement="Behavior is constant within a segment defined by change points.",
            violated_if="a change occurred that the change-point detector cannot see",
        ),
        Assumption(
            name="euclidean_feature_space",
            statement="Robust-z feature space with equal weights is a meaningful metric.",
            violated_if="features are strongly redundant, which double-weights a dimension",
        ),
    ]

    regimes: list[BehavioralRegime] = []
    for index, members in enumerate(clusters, start=1):
        keys = sorted({k for m in members for k in segments[m].vector})
        centroid = {
            k: float(np.mean([segments[m].vector[k] for m in members if k in segments[m].vector]))
            for k in keys
        }
        dispersion = {
            k: float(np.std([segments[m].vector[k] for m in members if k in segments[m].vector]))
            for k in keys
        }
        regime = BehavioralRegime(
            provenance=Provenance(
                method=REGIME_METHOD,
                method_version=REGIME_VERSION,
                parameters=config.as_dict(),
                inputs=[a.ref(role="segment_evidence") for a in o1_inputs],
                assumptions=assumptions,
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=float(max(0.0, min(0.9, 1.0 - np.mean(list(dispersion.values() or [0.0]))))),
                basis=(
                    "1 - mean within-regime dispersion in robust-z units, capped at "
                    "0.90; this measures internal coherence of the similarity class, "
                    "not that the class corresponds to anything real"
                ),
                calibrated=False,
            ),
            target_id=target_id,
            label=f"REGIME_{index}",
            feature_names=keys,
            centroid=centroid,
            dispersion=dispersion,
            member_segments=[(segments[m].start, segments[m].end) for m in members],
            n_members=len(members),
        )
        store.put(regime)
        regimes.append(regime)

    states: list[BehavioralState] = []
    for segment in segments:
        scored = sorted(
            (
                (_distance(segment.vector, r.centroid), r)
                for r in regimes
            ),
            key=lambda pair: (pair[0], pair[1].label),
        )
        candidates = [
            StateCandidate(
                regime_id=r.id,
                label=r.label,
                distance=float(d),
                score=float(1.0 / (1.0 + d)),
            )
            for d, r in scored
        ]
        best_d, best_regime = scored[0]
        single_candidate = len(scored) == 1
        second_d = scored[1][0] if not single_candidate else float("inf")

        if single_candidate:
            # Assigning a span to the only similarity class that exists is not
            # discrimination.  The label is applied — there is no ambiguity to
            # report — but its discriminative content is zero, and reporting a
            # margin of 1.0 here would be the single most misleading number the
            # state engine could emit.
            margin = 0.0
        elif (second_d + best_d) <= 1e-12:
            margin = 0.0
        else:
            margin = float((second_d - best_d) / (second_d + best_d))

        decided = single_candidate or margin >= config.discrimination_margin
        label = best_regime.label if decided else UNKNOWN_LABEL
        competing = [c.label for c in candidates[1:3]]

        # A regime whose only member is this segment was *defined* by it.  The
        # zero distance that follows is arithmetic, not evidence, and the
        # margin it produces (always 1.0) is the most flattering number in the
        # engine.  Such an assignment is reported at zero confidence.
        definitional = best_regime.n_members == 1 and (
            (segment.start, segment.end) in [tuple(m) for m in best_regime.member_segments]
        )

        if single_candidate:
            identifiability = Identifiability(
                status=IdentifiabilityStatus.NON_IDENTIFIABLE,
                discriminating_power=0.0,
                candidates_considered=[best_regime.label],
                reason=(
                    "only one regime was constructed over this record, so the label "
                    "names the whole of the observed behavior and discriminates "
                    "nothing. It is not evidence that the target had one mode."
                ),
            )
            unknown = Unknown(
                code=UnknownCode.NON_IDENTIFIABLE,
                statement=(
                    "no alternative regime existed to compare this span against"
                ),
                blocking_factors=["a single similarity class covers the whole record"],
                resolved_by=[
                    "observation of a span that differs from this one",
                    "a feature that splits the record into more than one class",
                ],
                scope=f"[{segment.start:.0f}, {segment.end:.0f}]",
            )
        elif decided:
            identifiability = Identifiability(
                status=IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE,
                discriminating_power=margin,
                candidates_considered=[c.label for c in candidates],
                reason=(
                    f"nearest regime {best_regime.label} is separated from the next by "
                    f"a normalised margin of {margin:.3f} (threshold "
                    f"{config.discrimination_margin}); the label names a similarity "
                    "class, not a mechanism"
                ),
            )
            unknown = None
        else:
            identifiability = Identifiability(
                status=IdentifiabilityStatus.NON_IDENTIFIABLE,
                discriminating_power=margin,
                candidates_considered=[c.label for c in candidates],
                reason=(
                    f"margin {margin:.3f} is below the discrimination threshold "
                    f"{config.discrimination_margin}; the observations do not "
                    f"distinguish {candidates[0].label} from {candidates[1].label}"
                    if len(candidates) > 1
                    else "only one regime exists; no discrimination was possible"
                ),
            )
            unknown = Unknown(
                code=UnknownCode.AMBIGUOUS,
                statement=(
                    "the available observations do not discriminate between the "
                    "candidate regimes for this span"
                ),
                blocking_factors=[
                    f"normalised margin {margin:.3f} < {config.discrimination_margin}",
                    "candidate regimes overlap in the measured feature space",
                ],
                resolved_by=[
                    "a feature that separates the candidates",
                    "a longer segment, reducing the variance of the segment vector",
                ],
                scope=f"[{segment.start:.0f}, {segment.end:.0f}]",
            )

        state = BehavioralState(
            provenance=Provenance(
                method=STATE_METHOD,
                method_version=STATE_VERSION,
                parameters=config.as_dict(),
                inputs=[r.ref(role="candidate_regime") for r in regimes],
                assumptions=assumptions,
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=float(0.0 if (not decided or definitional) else margin),
                basis=(
                    "the span is the sole member of the regime it was matched to, so "
                    "the match is definitional and carries no evidential weight"
                    if definitional
                    else (
                        f"normalised separation between the nearest and next-nearest "
                        f"regime centroids ({margin:.3f}); zero when the estimator "
                        "declines"
                    )
                ),
                calibrated=False,
                caveats=(
                    ["a state label is a similarity class, never ground truth"]
                    + (
                        [
                            "this regime has one member — it cannot be distinguished "
                            "from a single outlying segment"
                        ]
                        if definitional
                        else []
                    )
                ),
            ),
            unknown=unknown,
            target_id=target_id,
            label=label,
            span_start=segment.start,
            span_end=segment.end,
            candidates=candidates,
            competing_interpretations=[
                f"span could equally be {c}" for c in competing
            ]
            if not decided
            else [f"next-best reading: {c}" for c in competing],
            identifiability=identifiability,
        )
        store.put(state)
        states.append(state)

    transitions: list[StateTransition] = []
    cp_by_time = {cp.time: cp for cp in changepoints}
    for left, right in zip(states[:-1], states[1:]):
        boundary = right.span_start
        cp = cp_by_time.get(boundary)
        transition = StateTransition(
            provenance=Provenance(
                method=TRANSITION_METHOD,
                method_version=TRANSITION_VERSION,
                parameters={},
                inputs=[left.ref(role="from_state"), right.ref(role="to_state")],
                run_id=store.run_id,
            ),
            uncertainty=Uncertainty(
                confidence=float(
                    min(
                        left.uncertainty.confidence if left.uncertainty else 0.0,
                        right.uncertainty.confidence if right.uncertainty else 0.0,
                    )
                ),
                basis=(
                    "minimum of the two adjacent state confidences; a transition is "
                    "no better established than the weaker of the states it joins"
                ),
                calibrated=False,
            ),
            target_id=target_id,
            from_state_id=left.id,
            to_state_id=right.id,
            from_label=left.label,
            to_label=right.label,
            time=float(boundary),
            time_uncertainty_s=float(cp.time_uncertainty_s if cp else 0.0),
            changepoint_ids=[cp.id] if cp else [],
            magnitude=float(cp.magnitude if cp else 0.0),
        )
        store.put(transition)
        transitions.append(transition)

    return StateResult(
        regimes=regimes, states=states, transitions=transitions, segments=segments
    )
