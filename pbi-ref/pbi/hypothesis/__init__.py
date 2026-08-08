"""Hypothesis engine (O4): generation, falsification, adjudication."""

from .adjudicator import (
    AdjudicationConfig,
    HypothesisScore,
    adjudicate_family,
    current_status,
    reopen,
    score_one,
)
from .falsification import FalsificationContext, evaluate
from .generator import (
    EvidenceProposal,
    GenerationResult,
    HypothesisConfig,
    generate,
)

__all__ = [
    "generate",
    "GenerationResult",
    "HypothesisConfig",
    "EvidenceProposal",
    "evaluate",
    "FalsificationContext",
    "adjudicate_family",
    "AdjudicationConfig",
    "HypothesisScore",
    "score_one",
    "current_status",
    "reopen",
]
