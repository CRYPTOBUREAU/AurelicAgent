"""Evidence engine: links, and the accounting that keeps them independent."""

from .engine import EvidenceAggregate, aggregate, attach, support_and_contradiction

__all__ = ["attach", "aggregate", "support_and_contradiction", "EvidenceAggregate"]
