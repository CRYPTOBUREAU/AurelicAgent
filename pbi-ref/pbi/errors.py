"""Exception hierarchy for PBI-REF-001.

The exceptions are deliberately narrow: each one corresponds to a specific
architectural invariant that the implementation refuses to let a caller break.
"""

from __future__ import annotations


class PBIError(Exception):
    """Base class for all PBI reference-implementation errors."""


class SchemaViolation(PBIError):
    """A record does not satisfy the canonical data model."""


class EpistemicViolation(PBIError):
    """An artifact would have been created at an illegal epistemic level.

    Raised when a derivation would silently promote a claim across the
    epistemic ladder (see ``pbi.models.epistemics``), e.g. constructing a
    Hypothesis (O4) directly from Observations (O0).
    """


class ImmutabilityViolation(PBIError):
    """An attempt was made to mutate or delete an append-only record."""


class ProvenanceViolation(PBIError):
    """A derived artifact was created without a reconstructable lineage."""


class IngestRejection(PBIError):
    """A raw record could not be turned into a valid Observation."""
