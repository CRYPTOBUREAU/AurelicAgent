"""Adjudication: comparing competing hypotheses, and declining to.

Support and contradiction are aggregated separately (never netted into one
score before comparison) and both are computed over *independent observational
basis*, so a family whose three hypotheses all rest on the same six windows
cannot manufacture a winner out of pipeline depth.

Two guards against hypothesis lock-in:

* hypotheses are processed in sorted label order, never in generation order,
  so the same family adjudicates identically however it was generated;
* an exact tie is undecided.  There is no tiebreak on order, index or id.

The adjudicator's most important output is a *refusal*.  When the margin
between the top two is below ``required_margin`` the set names no leader and
carries an Unknown that says which two hypotheses the data failed to separate
and what would separate them.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..evidence import EvidenceAggregate, support_and_contradiction
from ..models import (
    Adjudication,
    FalsificationEvaluation,
    Hypothesis,
    HypothesisRevision,
    HypothesisSet,
    HypothesisStatus,
    Identifiability,
    IdentifiabilityStatus,
    Provenance,
    Uncertainty,
    Unknown,
    UnknownCode,
)
from ..provenance import ArtifactStore, ProvenanceGraph

METHOD = "hypothesis.adjudicate"
METHOD_VERSION = "1.1.0"


@dataclass
class AdjudicationConfig:
    required_margin: float = 0.20
    redundancy_threshold: float = 0.2
    min_support_to_decide: float = 0.3

    def as_dict(self) -> dict[str, float]:
        return {
            "required_margin": self.required_margin,
            "redundancy_threshold": self.redundancy_threshold,
            "min_support_to_decide": self.min_support_to_decide,
        }


@dataclass
class HypothesisScore:
    hypothesis: Hypothesis
    support: EvidenceAggregate
    contradiction: EvidenceAggregate
    rejected: bool
    weakened: bool
    untested: bool

    @property
    def net(self) -> float:
        if self.rejected:
            return 0.0
        value = self.support.total_weight - self.contradiction.total_weight
        return max(0.0, value * (0.5 if self.weakened else 1.0))

    @property
    def status(self) -> HypothesisStatus:
        if self.rejected:
            return HypothesisStatus.REJECTED
        if self.contradiction.total_weight > self.support.total_weight:
            return HypothesisStatus.WEAKENED
        if self.support.total_weight <= 0:
            return HypothesisStatus.UNRESOLVED
        if self.weakened:
            return HypothesisStatus.WEAKENED
        if self.untested:
            return HypothesisStatus.ACTIVE
        return HypothesisStatus.SUPPORTED


def score_one(
    graph: ProvenanceGraph,
    hypothesis: Hypothesis,
    evaluations: list[FalsificationEvaluation],
    config: AdjudicationConfig,
) -> HypothesisScore:
    support, contradiction = support_and_contradiction(
        graph, hypothesis.id, config.redundancy_threshold
    )
    mine = [e for e in evaluations if e.hypothesis_id == hypothesis.id]
    rejected = any(e.effect_applied == "REJECT" for e in mine)
    weakened = any(e.effect_applied == "WEAKEN" for e in mine)
    untested = bool(mine) and all(e.outcome == "NOT_EVALUABLE" for e in mine)
    return HypothesisScore(
        hypothesis=hypothesis,
        support=support,
        contradiction=contradiction,
        rejected=rejected,
        weakened=weakened,
        untested=untested,
    )


def _record_status(
    store: ArtifactStore,
    hypothesis: Hypothesis,
    score: HypothesisScore,
) -> HypothesisRevision | None:
    """Append an immutable revision if the status has moved.

    ``sequence`` is the position in this hypothesis's own revision chain, not a
    position within the family.  Getting that wrong would make the fold in
    :func:`current_status` order-dependent, and a belief history that cannot be
    replayed in order is not a history.
    """
    existing = sorted(
        (
            revision
            for revision in store.of_kind(HypothesisRevision)
            if revision.hypothesis_id == hypothesis.id
        ),
        key=lambda revision: revision.sequence,
    )
    current = existing[-1].to_status if existing else hypothesis.initial_status
    target = score.status
    if target is current:
        return None
    sequence = len(existing)
    evidence_ids = [*score.support.counted, *score.contradiction.counted]
    revision = HypothesisRevision(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={"sequence": sequence},
            inputs=[hypothesis.ref(role="hypothesis")],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=1.0,
            basis="status is a deterministic fold of the evidence and falsification records",
            calibrated=False,
        ),
        hypothesis_id=hypothesis.id,
        sequence=sequence,
        from_status=current,
        to_status=target,
        reason=(
            f"support {score.support.explain()}; "
            f"contradiction {score.contradiction.explain()}"
            + ("; a falsification condition rejected it" if score.rejected else "")
            + ("; all falsifiers were non-evaluable" if score.untested else "")
        ),
        evidence_ids=evidence_ids,
    )
    store.put(revision)
    return revision


def adjudicate_family(
    store: ArtifactStore,
    graph: ProvenanceGraph,
    target_id: str,
    family: str,
    hypotheses: list[Hypothesis],
    evaluations: list[FalsificationEvaluation],
    config: AdjudicationConfig | None = None,
) -> tuple[HypothesisSet, list[HypothesisScore], list[HypothesisRevision]]:
    """Score, rank and (possibly) decide one family of competing hypotheses."""
    config = config or AdjudicationConfig()
    ordered = sorted(hypotheses, key=lambda h: h.label)
    scores = [score_one(graph, h, evaluations, config) for h in ordered]

    revisions: list[HypothesisRevision] = []
    for score in scores:
        revision = _record_status(store, score.hypothesis, score)
        if revision is not None:
            revisions.append(revision)

    ranked = sorted(scores, key=lambda s: (-s.net, s.hypothesis.label))
    leader = ranked[0] if ranked else None
    runner_up = ranked[1] if len(ranked) > 1 else None

    leading_net = leader.net if leader else 0.0
    runner_net = runner_up.net if runner_up else 0.0
    denominator = leading_net + runner_net
    margin = float((leading_net - runner_net) / denominator) if denominator > 0 else 0.0

    decided = bool(
        leader
        and leading_net >= config.min_support_to_decide
        and margin >= config.required_margin
    )

    unknown: Unknown | None = None
    if not decided:
        if leading_net <= 0:
            code = UnknownCode.INSUFFICIENT_DATA
            statement = (
                f"no hypothesis in {family} accumulated independent supporting "
                "evidence"
            )
        elif runner_up is not None and margin < config.required_margin:
            code = UnknownCode.AMBIGUOUS
            statement = (
                f"the available observations do not discriminate between "
                f"{leader.hypothesis.label} and {runner_up.hypothesis.label}"
            )
        else:
            code = UnknownCode.UNRESOLVED
            statement = f"{family} could not be resolved with the available evidence"
        unknown = Unknown(
            code=code,
            statement=statement,
            blocking_factors=[
                f"margin {margin:.3f} < required {config.required_margin}",
                f"leading independent basis: "
                f"{leader.support.independent_basis if leader else 0} observations",
            ],
            resolved_by=sorted(
                {
                    d.statement
                    for score in scores
                    for d in score.hypothesis.discriminating_observations
                }
            )
            or ["an observation that separates the candidate explanations"],
            scope=family,
        )

    identifiability = Identifiability(
        status=(
            IdentifiabilityStatus.PARTIALLY_IDENTIFIABLE
            if decided
            else IdentifiabilityStatus.NON_IDENTIFIABLE
        ),
        discriminating_power=margin,
        candidates_considered=[s.hypothesis.label for s in ranked],
        reason=(
            f"normalised support margin {margin:.3f} against a required "
            f"{config.required_margin}"
            + (
                "; deciding does not make the leading hypothesis true, only "
                "better supported than its stated competitors"
                if decided
                else ""
            )
        ),
    )

    hypothesis_set = HypothesisSet(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters=config.as_dict(),
            inputs=[h.ref(role="member") for h in ordered],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=float(margin if decided else 0.0),
            basis=(
                "normalised margin between the leading and runner-up independent "
                "support masses; zero when the set is not decided"
            ),
            calibrated=False,
            caveats=[
                "confidence in a set is confidence in a comparison, not in the "
                "truth of any member"
            ],
        ),
        unknown=unknown,
        target_id=target_id,
        family=family,
        scope_start=min(h.scope_start for h in ordered),
        scope_end=max(h.scope_end for h in ordered),
        hypothesis_ids=[h.id for h in ordered],
        adjudication=Adjudication(
            leading_hypothesis_id=leader.hypothesis.id if decided and leader else None,
            runner_up_id=runner_up.hypothesis.id if runner_up else None,
            leading_support=leading_net,
            runner_up_support=runner_net,
            margin=margin,
            required_margin=config.required_margin,
            decided=decided,
            independent_basis={
                s.hypothesis.label: s.support.independent_basis for s in ranked
            },
            note=(
                "leader named"
                if decided
                else "no leader named; see the attached Unknown"
            ),
        ),
        identifiability=identifiability,
    )
    store.put(hypothesis_set)
    return hypothesis_set, scores, revisions


def reopen(
    store: ArtifactStore,
    hypothesis: Hypothesis,
    from_status: HypothesisStatus,
    reason: str,
    evidence_ids: list[str] | None = None,
    sequence: int | None = None,
) -> HypothesisRevision:
    """Move a settled hypothesis back into contention.

    Present so that belief can move in both directions.  A store that can only
    append SUPPORTED revisions implements a ratchet, not an analysis.
    """
    if sequence is None:
        sequence = sum(
            1
            for revision in store.of_kind(HypothesisRevision)
            if revision.hypothesis_id == hypothesis.id
        )
    revision = HypothesisRevision(
        provenance=Provenance(
            method="hypothesis.reopen",
            method_version="1.0.0",
            parameters={"reason": reason},
            inputs=[hypothesis.ref(role="hypothesis")],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=1.0,
            basis="an explicit analyst or pipeline action, recorded as such",
            calibrated=False,
        ),
        hypothesis_id=hypothesis.id,
        sequence=sequence,
        from_status=from_status,
        to_status=HypothesisStatus.REOPENED,
        reason=reason,
        evidence_ids=evidence_ids or [],
    )
    store.put(revision)
    return revision


def current_status(
    store: ArtifactStore, hypothesis: Hypothesis
) -> tuple[HypothesisStatus, list[HypothesisRevision]]:
    """Fold the revision history into a current status."""
    revisions = sorted(
        (
            r
            for r in store.of_kind(HypothesisRevision)
            if r.hypothesis_id == hypothesis.id
        ),
        key=lambda r: (r.sequence, r.id),
    )
    status = hypothesis.initial_status
    for revision in revisions:
        status = revision.to_status
    return status, revisions
