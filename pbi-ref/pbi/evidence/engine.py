"""Evidence construction and the accounting that stops it double-counting.

An anomaly, the change point that separates the same two windows, and the
state transition inferred from that change point are three artifacts.  They
are not three pieces of evidence: they are one observation set, read three
times.  A support score that adds all three is measuring the length of the
pipeline, not the strength of the case.

:func:`aggregate` therefore scores evidence by *novel observational basis*.
Each item contributes ``weight * (fraction of its root observations not already
counted)``, and an item whose basis is almost entirely already counted is
dropped and reported as redundant.  The redundancy is surfaced in the
assessment rather than silently absorbed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import (
    Artifact,
    Evidence,
    EvidencePolarity,
    Hypothesis,
    Provenance,
    Uncertainty,
)
from ..provenance import ArtifactStore, ProvenanceGraph

METHOD = "evidence.attach"
METHOD_VERSION = "1.0.0"


@dataclass
class EvidenceAggregate:
    """The result of scoring a set of evidence items for one hypothesis."""

    total_weight: float = 0.0
    counted: list[str] = field(default_factory=list)
    redundant: list[str] = field(default_factory=list)
    independent_basis: int = 0
    discounts: dict[str, float] = field(default_factory=dict)

    def explain(self) -> str:
        if not self.counted and not self.redundant:
            return "no evidence"
        parts = [
            f"{len(self.counted)} item(s) counted over {self.independent_basis} "
            f"independent observations, total weight {self.total_weight:.3f}"
        ]
        if self.redundant:
            parts.append(
                f"{len(self.redundant)} item(s) dropped as redundant (their "
                "observational basis was already counted)"
            )
        return "; ".join(parts)


def attach(
    store: ArtifactStore,
    graph: ProvenanceGraph,
    hypothesis: Hypothesis,
    source: Artifact,
    polarity: EvidencePolarity,
    weight: float,
    rationale: str,
) -> Evidence:
    """Create an evidence link from ``source`` to ``hypothesis``."""
    roots = graph.root_observations(source.id)
    evidence = Evidence(
        provenance=Provenance(
            method=METHOD,
            method_version=METHOD_VERSION,
            parameters={"polarity": polarity.value, "weight": weight},
            inputs=[
                hypothesis.ref(role="hypothesis"),
                source.ref(role="evidence_source"),
            ],
            run_id=store.run_id,
        ),
        uncertainty=Uncertainty(
            confidence=float(weight),
            basis=(
                "evidence weight assigned by the generating rule; it expresses how "
                "much the rule believes this artifact bears on the hypothesis, not "
                "how likely the hypothesis is"
            ),
            calibrated=False,
        ),
        hypothesis_id=hypothesis.id,
        source_artifact_id=source.id,
        source_kind=source.kind,
        source_level=source.level,
        polarity=polarity,
        weight=float(weight),
        rationale=rationale,
        root_observation_ids=roots,
        basis_size=len(roots),
    )
    store.put(evidence)
    return evidence


def aggregate(
    evidences: list[Evidence],
    redundancy_threshold: float = 0.2,
) -> EvidenceAggregate:
    """Score evidence by novel observational basis.

    ``redundancy_threshold`` is the minimum fraction of an item's root
    observations that must be new for the item to count at all.
    """
    result = EvidenceAggregate()
    seen: set[str] = set()
    for evidence in sorted(evidences, key=lambda e: (-e.weight, e.id)):
        basis = set(evidence.root_observation_ids)
        if not basis:
            novelty = 1.0
        else:
            novelty = len(basis - seen) / len(basis)
        if basis and novelty < redundancy_threshold:
            result.redundant.append(evidence.id)
            result.discounts[evidence.id] = 0.0
            continue
        contribution = evidence.weight * novelty
        result.total_weight += contribution
        result.counted.append(evidence.id)
        result.discounts[evidence.id] = novelty
        seen |= basis
    result.independent_basis = len(seen)
    return result


def support_and_contradiction(
    graph: ProvenanceGraph,
    hypothesis_id: str,
    redundancy_threshold: float = 0.2,
) -> tuple[EvidenceAggregate, EvidenceAggregate]:
    """Aggregate supporting and contradicting evidence separately.

    They are never netted into a single score.  "Two strong supports and two
    strong contradictions" is a different epistemic situation from "no
    evidence", and a single number cannot tell them apart.
    """
    supporting = aggregate(graph.supporting_evidence(hypothesis_id), redundancy_threshold)
    contradicting = aggregate(graph.contradicting_evidence(hypothesis_id), redundancy_threshold)
    return supporting, contradicting
