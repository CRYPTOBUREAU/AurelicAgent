"""Hypothesis generation.

Rule-based, not learned, and not language-model driven.  Every hypothesis is
produced by a named rule that also names its competitors, so the alternative
explanations exist before any evidence is weighed.  That ordering is the
implementation's defence against hypothesis lock-in: there is no code path in
which a first hypothesis is scored and a rival is invented afterwards to
justify the score.

Three families are generated:

``REGIME_CHANGE@t``   why a detected behavioral change occurred: a genuine
                      regime transition, an observation artifact, or an
                      ordinary fluctuation of one unchanged process.
``TIMING_CHANGE@t``   why a recurrence interval changed: the process retimed,
                      or the sampling aliased.
``REGIME_IDENTITY@s`` which of two overlapping regimes generated a span whose
                      state estimate declined to choose.

The third family exists specifically to produce sets that *cannot* be
adjudicated.  An implementation that only generates hypotheses it can settle
never demonstrates the behavior PBI-ARCH-001 §10 requires.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import (
    Artifact,
    Assumption,
    BehavioralState,
    ChangePoint,
    DiscriminatingObservation,
    EvidencePolarity,
    FalsificationCondition,
    Hypothesis,
    Pattern,
    PatternType,
    PredicateKind,
    Provenance,
    StateTransition,
    Uncertainty,
)
from ..provenance import ArtifactStore
from ..state import UNKNOWN_LABEL

METHOD = "hypothesis.generate.rule_based"
METHOD_VERSION = "1.1.0"


@dataclass
class HypothesisConfig:
    #: how far either side of a change a pattern must be to count as local
    locality_s: float = 1200.0
    min_shift_ratio: float = 0.25
    sparse_observation_threshold: int = 10

    def as_dict(self) -> dict[str, float | int]:
        return {
            "locality_s": self.locality_s,
            "min_shift_ratio": self.min_shift_ratio,
            "sparse_observation_threshold": self.sparse_observation_threshold,
        }


@dataclass
class EvidenceProposal:
    """A link the generator proposes; realised by the evidence engine."""

    hypothesis_label: str
    source: Artifact
    polarity: EvidencePolarity
    weight: float
    rationale: str


@dataclass
class GenerationResult:
    hypotheses: list[Hypothesis] = field(default_factory=list)
    proposals: list[EvidenceProposal] = field(default_factory=list)
    families: dict[str, list[str]] = field(default_factory=dict)

    def by_label(self, label: str) -> Hypothesis | None:
        for h in self.hypotheses:
            if h.label == label:
                return h
        return None


ASSUMPTIONS = [
    Assumption(
        name="closed_explanation_set",
        statement=(
            "The generated competitors are treated as the candidate explanations. "
            "No claim is made that they exhaust the possibilities."
        ),
        violated_if="the true explanation is outside the rule set",
    ),
    Assumption(
        name="passive_observation_only",
        statement="No intervention or probing was performed on the target.",
        violated_if="an active measurement was interleaved with the record",
    ),
]


def _near(time: float, artifact_time: float, locality_s: float) -> bool:
    return abs(artifact_time - time) <= locality_s


def _make(
    store: ArtifactStore,
    target_id: str,
    label: str,
    statement: str,
    family: str,
    scope: tuple[float, float],
    anchors: list[Artifact],
    supports: list[Artifact],
    falsifiers: list[FalsificationCondition],
    discriminators: list[DiscriminatingObservation],
    competitors: list[str],
    config: HypothesisConfig,
) -> Hypothesis:
    """Construct one hypothesis.

    ``anchors`` must contain at least one O3 artifact; the epistemic rules will
    refuse the construction otherwise, which is the intended behavior — a
    hypothesis floating free of any state inference is not permitted.
    """
    inputs = [a.ref(role="anchor") for a in anchors]
    inputs += [
        a.ref(role="motivating_artifact")
        for a in supports
        if a.id not in {x.id for x in anchors}
    ]
    hypothesis = Hypothesis(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={**config.as_dict(), "rule": label.split("::")[0]},
            inputs=inputs,
            assumptions=ASSUMPTIONS,
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=0.0,
            basis=(
                "a newly generated hypothesis carries no confidence; confidence is "
                "assigned only by evidence aggregation and adjudication"
            ),
            calibrated=False,
        ),
        target_id=target_id,
        label=label,
        statement=statement,
        generator=METHOD,
        family=family,
        scope_start=scope[0],
        scope_end=scope[1],
        falsification_conditions=falsifiers,
        discriminating_observations=discriminators,
        competes_with=competitors,
    )
    store.put(hypothesis)
    return hypothesis


def generate(
    store: ArtifactStore,
    target_id: str,
    states: list[BehavioralState],
    transitions: list[StateTransition],
    changepoints: list[ChangePoint],
    patterns: list[Pattern],
    config: HypothesisConfig | None = None,
) -> GenerationResult:
    """Generate all hypothesis families for one target."""
    config = config or HypothesisConfig()
    result = GenerationResult()

    anomalies = [p for p in patterns if p.pattern_type is PatternType.ANOMALY]
    periodicities = [p for p in patterns if p.pattern_type is PatternType.PERIODICITY]

    # ---- family 1: why did behavior change? ------------------------------
    for transition in transitions:
        t = transition.time
        family = f"REGIME_CHANGE@{t:.0f}"
        scope = (transition.time - config.locality_s, transition.time + config.locality_s)
        local_cps = [cp for cp in changepoints if _near(t, cp.time, config.locality_s)]
        local_anoms = [p for p in anomalies if _near(t, p.window_start, config.locality_s)]

        h_regime = f"H_REGIME_TRANSITION::{family}"
        h_artifact = f"H_OBSERVATION_ARTIFACT::{family}"
        h_noise = f"H_STOCHASTIC_FLUCTUATION::{family}"
        competitors = [h_regime, h_artifact, h_noise]

        shared_discriminators = [
            DiscriminatingObservation(
                statement=(
                    "observation counts per window on both sides of the change, from "
                    "a second independent sensor"
                ),
                would_support=[h_regime, h_noise],
                would_contradict=[h_artifact],
                obtainable_passively=True,
            ),
            DiscriminatingObservation(
                statement=(
                    "continued observation past the change: a regime transition "
                    "persists, a fluctuation reverts within a few windows"
                ),
                would_support=[h_regime],
                would_contradict=[h_noise],
                obtainable_passively=True,
            ),
        ]

        hypotheses = [
            _make(
                store, target_id, h_regime,
                statement=(
                    f"The behavioral change at t={t:.0f}s is consistent with a "
                    f"transition between operational regimes "
                    f"({transition.from_label} -> {transition.to_label})."
                ),
                family=family, scope=scope,
                anchors=[transition],
                supports=[*local_cps, *local_anoms],
                falsifiers=[
                    FalsificationCondition(
                        condition_id="F1_no_changepoint",
                        statement=(
                            "No change point is detected within the locality window "
                            "around the claimed transition."
                        ),
                        predicate=PredicateKind.CHANGEPOINT_ABSENT_IN_WINDOW,
                        parameters={"start": scope[0], "end": scope[1]},
                        effect_if_true="REJECT",
                    ),
                    FalsificationCondition(
                        condition_id="F2_same_state",
                        statement=(
                            "The states on either side of the claimed transition carry "
                            "the same label."
                        ),
                        predicate=PredicateKind.STATE_LABELS_EQUAL,
                        parameters={
                            "from_state_id": transition.from_state_id,
                            "to_state_id": transition.to_state_id,
                        },
                        effect_if_true="REJECT",
                    ),
                    FalsificationCondition(
                        condition_id="F3_small_shift",
                        statement=(
                            "The level shift at the change point is small relative to "
                            "the pre-change level."
                        ),
                        predicate=PredicateKind.FEATURE_SHIFT_BELOW,
                        parameters={
                            "time": t,
                            "ratio": config.min_shift_ratio,
                        },
                        effect_if_true="WEAKEN",
                    ),
                ],
                discriminators=shared_discriminators,
                competitors=[h_artifact, h_noise],
                config=config,
            ),
            _make(
                store, target_id, h_artifact,
                statement=(
                    f"The apparent change at t={t:.0f}s reflects a change in what was "
                    "observed rather than in the target: coverage, sampling density or "
                    "sensor behavior changed."
                ),
                family=family, scope=scope,
                anchors=[transition],
                supports=list(local_cps),
                falsifiers=[
                    FalsificationCondition(
                        condition_id="F1_coverage_stable",
                        statement=(
                            "Observation density after the change is not below the "
                            "sparsity threshold, so coverage did not collapse."
                        ),
                        predicate=PredicateKind.OBSERVATION_COUNT_BELOW,
                        parameters={
                            "start": t,
                            "end": scope[1],
                            "threshold": config.sparse_observation_threshold,
                        },
                        negate=True,
                        effect_if_true="REJECT",
                    ),
                ],
                discriminators=shared_discriminators,
                competitors=[h_regime, h_noise],
                config=config,
            ),
            _make(
                store, target_id, h_noise,
                statement=(
                    f"The apparent change at t={t:.0f}s is an ordinary fluctuation of a "
                    "single unchanged process, not a change of regime."
                ),
                family=family, scope=scope,
                anchors=[transition],
                supports=[],
                falsifiers=[
                    FalsificationCondition(
                        condition_id="F1_large_shift",
                        statement=(
                            "The level shift at the change point is large relative to "
                            "the pre-change level, which ordinary fluctuation does not "
                            "produce."
                        ),
                        predicate=PredicateKind.FEATURE_SHIFT_BELOW,
                        parameters={"time": t, "ratio": config.min_shift_ratio},
                        negate=True,
                        effect_if_true="WEAKEN",
                    ),
                    FalsificationCondition(
                        condition_id="F2_anomaly_cluster",
                        statement=(
                            "The anomaly rate around the change exceeds the background "
                            "rate, which a single stationary process does not produce."
                        ),
                        predicate=PredicateKind.ANOMALY_RATE_ABOVE,
                        parameters={
                            "start": scope[0],
                            "end": scope[1],
                            "threshold": 0.3,
                        },
                        effect_if_true="WEAKEN",
                    ),
                ],
                discriminators=shared_discriminators,
                competitors=[h_regime, h_artifact],
                config=config,
            ),
        ]
        result.hypotheses.extend(hypotheses)
        result.families[family] = [h.label for h in hypotheses]

        for artifact in local_cps:
            result.proposals.append(
                EvidenceProposal(
                    h_regime, artifact, EvidencePolarity.SUPPORTS, 0.6,
                    f"change point on {artifact.feature_name} at t={artifact.time:.0f}s "
                    f"with magnitude {artifact.magnitude:.4g}",
                )
            )
            result.proposals.append(
                EvidenceProposal(
                    h_noise, artifact, EvidencePolarity.CONTRADICTS, 0.4,
                    "a statistically supported change point is not what an unchanged "
                    "process produces",
                )
            )
        for artifact in local_anoms:
            result.proposals.append(
                EvidenceProposal(
                    h_regime, artifact, EvidencePolarity.SUPPORTS, 0.35,
                    f"anomaly in {artifact.feature_name} local to the transition",
                )
            )
        result.proposals.append(
            EvidenceProposal(
                h_regime, transition, EvidencePolarity.SUPPORTS, 0.5,
                f"state estimate changed from {transition.from_label} to "
                f"{transition.to_label} at this boundary",
            )
        )
        if transition.from_label == transition.to_label:
            result.proposals.append(
                EvidenceProposal(
                    h_regime, transition, EvidencePolarity.CONTRADICTS, 0.7,
                    "the state estimate did not change across the boundary",
                )
            )

    # ---- family 2: why did the timing change? ----------------------------
    for transition in transitions:
        t = transition.time
        before = [p for p in periodicities if p.window_end <= t]
        after = [p for p in periodicities if p.window_start >= t]
        if not before or not after:
            continue
        p_before = float(before[-1].measurements.get("period_s") or 0.0)  # type: ignore[arg-type]
        p_after = float(after[0].measurements.get("period_s") or 0.0)  # type: ignore[arg-type]
        if p_before <= 0 or p_after <= 0:
            continue
        relative = abs(p_after - p_before) / max(p_before, 1e-9)
        if relative < 0.2:
            continue

        family = f"TIMING_CHANGE@{t:.0f}"
        scope = (before[-1].window_start, after[0].window_end)
        h_retime = f"H_PROCESS_RETIMED::{family}"
        h_alias = f"H_SAMPLING_ALIAS::{family}"

        hypotheses = [
            _make(
                store, target_id, h_retime,
                statement=(
                    f"The recurrence interval changed from ~{p_before:.0f}s to "
                    f"~{p_after:.0f}s because the generating process retimed."
                ),
                family=family, scope=scope,
                anchors=[transition],
                supports=[before[-1], after[0]],
                falsifiers=[
                    FalsificationCondition(
                        condition_id="F1_period_persists",
                        statement=(
                            "Periodicity with the pre-change period is still detected "
                            "after the change."
                        ),
                        predicate=PredicateKind.PERIODICITY_PERSISTS_ACROSS,
                        parameters={
                            "time": t,
                            "end": t + config.locality_s,
                            "period_s": p_before,
                            "tolerance": 0.2,
                        },
                        effect_if_true="REJECT",
                    )
                ],
                discriminators=[
                    DiscriminatingObservation(
                        statement=(
                            "event timestamps at finer resolution around the change: "
                            "a retimed process shows a clean interval step, an alias "
                            "shows the same underlying interval sampled differently"
                        ),
                        would_support=[h_retime],
                        would_contradict=[h_alias],
                    )
                ],
                competitors=[h_alias],
                config=config,
            ),
            _make(
                store, target_id, h_alias,
                statement=(
                    f"The apparent interval change at t={t:.0f}s is an artifact of "
                    "sampling: the underlying period is unchanged and is aliased by "
                    "the observation cadence."
                ),
                family=family, scope=scope,
                anchors=[transition],
                supports=[after[0]],
                falsifiers=[
                    FalsificationCondition(
                        condition_id="F1_coverage_stable",
                        statement=(
                            "Observation density after the change is not below the "
                            "sparsity threshold, so aliasing has no mechanism."
                        ),
                        predicate=PredicateKind.OBSERVATION_COUNT_BELOW,
                        parameters={
                            "start": t,
                            "end": scope[1],
                            "threshold": config.sparse_observation_threshold,
                        },
                        negate=True,
                        effect_if_true="REJECT",
                    )
                ],
                discriminators=[],
                competitors=[h_retime],
                config=config,
            ),
        ]
        result.hypotheses.extend(hypotheses)
        result.families[family] = [h.label for h in hypotheses]
        result.proposals.append(
            EvidenceProposal(
                h_retime, after[0], EvidencePolarity.SUPPORTS, 0.5,
                f"post-change periodicity at ~{p_after:.0f}s",
            )
        )
        result.proposals.append(
            EvidenceProposal(
                h_retime, before[-1], EvidencePolarity.SUPPORTS, 0.4,
                f"pre-change periodicity at ~{p_before:.0f}s differs by "
                f"{relative:.0%}",
            )
        )

    # ---- family 3: which regime generated an undecided span? -------------
    for state in states:
        if state.label != UNKNOWN_LABEL or len(state.candidates) < 2:
            continue
        family = f"REGIME_IDENTITY@{state.span_start:.0f}"
        labels = []
        hypotheses = []
        for candidate in state.candidates[:2]:
            label = f"H_GENERATED_BY_{candidate.label}::{family}"
            labels.append(label)
        for candidate, label in zip(state.candidates[:2], labels):
            hypotheses.append(
                _make(
                    store, target_id, label,
                    statement=(
                        f"The span [{state.span_start:.0f}, {state.span_end:.0f}] was "
                        f"generated by the process characterised by {candidate.label}."
                    ),
                    family=family,
                    scope=(state.span_start, state.span_end),
                    anchors=[state],
                    supports=[],
                    falsifiers=[
                        FalsificationCondition(
                            condition_id="F1_state_decided_otherwise",
                            statement=(
                                "The state estimator assigns this span to a different "
                                "regime with an adequate margin."
                            ),
                            predicate=PredicateKind.STATE_LABELS_EQUAL,
                            parameters={
                                "from_state_id": state.id,
                                "expected_label": candidate.label,
                            },
                            negate=True,
                            effect_if_true="WEAKEN",
                        )
                    ],
                    discriminators=[
                        DiscriminatingObservation(
                            statement=(
                                "a feature that separates the candidate regimes — none "
                                "of the extracted features does so for this span"
                            ),
                            would_support=[labels[0]],
                            would_contradict=[labels[1]] if len(labels) > 1 else [],
                        )
                    ],
                    competitors=[other for other in labels if other != label],
                    config=config,
                )
            )
            result.proposals.append(
                EvidenceProposal(
                    label, state, EvidencePolarity.SUPPORTS,
                    float(round(candidate.score, 6)),
                    f"segment vector lies at distance {candidate.distance:.3f} from "
                    f"{candidate.label}",
                )
            )
        result.hypotheses.extend(hypotheses)
        result.families[family] = [h.label for h in hypotheses]

    return result
