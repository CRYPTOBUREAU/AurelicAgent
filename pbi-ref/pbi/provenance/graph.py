"""Lineage queries over the artifact store.

This module answers the six questions PBI-ARCH-001 §8 says the implementation
must be able to answer:

    why does this hypothesis exist?          -> :func:`explain`
    what observations support it?            -> :func:`root_observations`
    which algorithm produced the pattern?    -> ``artifact.provenance.method``
    which version of that algorithm?         -> ``provenance.method_version``
    what assumptions were active?            -> :func:`active_assumptions`
    what evidence contradicts it?            -> :func:`contradicting_evidence`

A dict-of-lists adjacency is used rather than a graph library: the lineage is
a DAG of a few thousand nodes, and keeping the dependency list at two packages
was worth more than the convenience.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models import Artifact, Assumption, EpistemicLevel, Evidence, EvidencePolarity
from .store import ArtifactStore


@dataclass
class LineageNode:
    """One node of a rendered lineage tree."""

    artifact_id: str
    kind: str
    level: EpistemicLevel
    summary: str
    method: str
    method_version: str
    role: str = "input"
    truncated: bool = False
    children: list["LineageNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "level": self.level.value,
            "summary": self.summary,
            "method": self.method,
            "method_version": self.method_version,
            "role": self.role,
            "truncated": self.truncated,
            "inputs": [c.to_dict() for c in self.children],
        }


def _summarize(artifact: Artifact) -> str:
    """A one-line human description, used by explain output."""
    kind = artifact.kind
    get = lambda name, default="": getattr(artifact, name, default)  # noqa: E731
    if kind in ("Observation", "NormalizedObservation"):
        return f"{get('channel')}@{get('timestamp'):.1f} = {get('value')}"
    if kind == "Feature":
        return f"{get('name')} [{get('channel')}] = {get('value')}"
    if kind == "Baseline":
        return f"baseline({get('feature_name')}, {get('baseline_kind')})"
    if kind == "Pattern":
        return f"{get('pattern_type')} on {get('feature_name')}: {get('description')}"
    if kind == "ChangePoint":
        return f"change at t={get('time'):.1f} on {get('feature_name')} ({get('direction')})"
    if kind == "Relationship":
        return f"{get('left')} ~ {get('right')} r={get('coefficient'):.3f}"
    if kind == "BehavioralRegime":
        return f"regime {get('label')} ({get('n_members')} segments)"
    if kind == "BehavioralState":
        return f"state {get('label')} over [{get('span_start'):.0f}, {get('span_end'):.0f}]"
    if kind == "StateTransition":
        return f"{get('from_label')} -> {get('to_label')} at t={get('time'):.1f}"
    if kind == "Hypothesis":
        return f"{get('label')}: {get('statement')}"
    if kind == "Evidence":
        return f"{get('polarity')} (w={get('weight'):.2f}) {get('rationale')}"
    if kind == "FalsificationEvaluation":
        return f"{get('condition_id')} -> {get('outcome')}"
    if kind == "HypothesisSet":
        return f"set[{get('family')}] decided={get('adjudication').decided}"
    if kind == "BehavioralFingerprint":
        return f"fingerprint v{get('fingerprint_version')} for {get('target_id')}"
    if kind == "PBIAssessment":
        return f"assessment v{get('assessment_version')}"
    return kind


class ProvenanceGraph:
    """Lineage navigation over an :class:`ArtifactStore`."""

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        # Lineage is a DAG over an append-only store, so an edge that exists
        # never disappears; memoising parent lookups is safe and turns the
        # per-node SQL round trip into a one-off cost.  Newly written artifacts
        # are simply absent from the cache and fetched on first use.
        self._parents: dict[str, list[str]] = {}
        self._roots: dict[str, list[str]] = {}

    def _parents_of(self, artifact_id: str) -> list[str]:
        cached = self._parents.get(artifact_id)
        if cached is None:
            cached = self.store.parents_of(artifact_id)
            self._parents[artifact_id] = cached
        return cached

    # -- lineage -----------------------------------------------------------

    def ancestors(self, artifact_id: str) -> set[str]:
        """Every artifact transitively consumed by ``artifact_id``."""
        seen: set[str] = set()
        stack = list(self._parents_of(artifact_id))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._parents_of(current))
        return seen

    def descendants(self, artifact_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.store.children_of(artifact_id))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.store.children_of(current))
        return seen

    def root_observations(self, artifact_id: str) -> list[str]:
        """The O0 observations an artifact ultimately rests on, sorted.

        This is the unit of evidential independence: two artifacts with the
        same root observation set carry the same information once, however
        many analytical steps separate them.
        """
        cached = self._roots.get(artifact_id)
        if cached is not None:
            return cached
        roots = {
            aid
            for aid in self.ancestors(artifact_id)
            if aid.startswith(("obs:", "nobs:"))
        }
        # normalised observations are restatements of raw ones; collapse to raw
        collapsed: set[str] = set()
        for aid in roots:
            if aid.startswith("nobs:"):
                art = self.store.try_get(aid)
                source = getattr(art, "source_observation_id", None)
                collapsed.add(source or aid)
            else:
                collapsed.add(aid)
        result = sorted(collapsed)
        self._roots[artifact_id] = result
        return result

    def active_assumptions(self, artifact_id: str) -> list[Assumption]:
        """Assumptions declared anywhere in an artifact's lineage."""
        ids = {artifact_id} | self.ancestors(artifact_id)
        out: dict[tuple[str, str], Assumption] = {}
        for aid in sorted(ids):
            art = self.store.try_get(aid)
            if art is None:
                continue
            for assumption in art.provenance.assumptions:
                out[(assumption.name, assumption.statement)] = assumption
        return [out[key] for key in sorted(out)]

    def method_versions(self, artifact_id: str) -> dict[str, str]:
        ids = {artifact_id} | self.ancestors(artifact_id)
        versions: dict[str, str] = {}
        for aid in sorted(ids):
            art = self.store.try_get(aid)
            if art is None:
                continue
            versions[art.provenance.method] = art.provenance.method_version
        return versions

    # -- evidence ----------------------------------------------------------

    def evidence_for(self, hypothesis_id: str) -> list[Evidence]:
        return [
            ev
            for ev in self.store.of_kind(Evidence)
            if ev.hypothesis_id == hypothesis_id
        ]

    def supporting_evidence(self, hypothesis_id: str) -> list[Evidence]:
        return [
            ev
            for ev in self.evidence_for(hypothesis_id)
            if ev.polarity is EvidencePolarity.SUPPORTS
        ]

    def contradicting_evidence(self, hypothesis_id: str) -> list[Evidence]:
        return [
            ev
            for ev in self.evidence_for(hypothesis_id)
            if ev.polarity is EvidencePolarity.CONTRADICTS
        ]

    # -- rendering ---------------------------------------------------------

    def lineage_tree(
        self,
        artifact_id: str,
        max_depth: int = 6,
        max_children: int = 4,
        role: str = "root",
    ) -> LineageNode:
        """Build a lineage tree, breadth-limited so O0 fan-out stays readable.

        A Feature over a 60-observation window has 60 parents.  Printing all
        of them buries the structure, so children are capped and the cap is
        reported (``truncated``) rather than hidden.
        """
        art = self.store.get(artifact_id)
        node = LineageNode(
            artifact_id=art.id,
            kind=art.kind,
            level=art.level,
            summary=_summarize(art),
            method=art.provenance.method,
            method_version=art.provenance.method_version,
            role=role,
        )
        if max_depth <= 0:
            node.truncated = bool(art.provenance.inputs)
            return node
        refs = art.provenance.inputs
        shown = refs[:max_children]
        node.truncated = len(refs) > len(shown)
        for ref in shown:
            if self.store.try_get(ref.id) is None:
                continue
            node.children.append(
                self.lineage_tree(ref.id, max_depth - 1, max_children, role=ref.role)
            )
        return node


def render_tree(node: LineageNode, indent: str = "", is_last: bool = True) -> str:
    """ASCII rendering of a :class:`LineageNode`."""
    connector = "└── " if is_last else "├── "
    head = f"{indent}{connector}" if indent or not is_last else ""
    line = (
        f"{head}[{node.level.value}] {node.kind} {node.artifact_id[:18]} "
        f"— {node.summary}"
    )
    if node.method:
        line += f"  ({node.method} v{node.method_version})"
    lines = [line]
    child_indent = indent + ("    " if is_last else "│   ") if head else ""
    n = len(node.children)
    for i, child in enumerate(node.children):
        lines.append(render_tree(child, child_indent, i == n - 1))
    if node.truncated:
        lines.append(f"{child_indent}└── … further inputs elided (breadth limit)")
    return "\n".join(lines)
