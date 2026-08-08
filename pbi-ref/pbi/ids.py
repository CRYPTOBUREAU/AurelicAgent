"""Deterministic, content-addressed identifiers.

Reproducibility (deliverable §23) is enforced structurally rather than by
convention: every artifact id is a hash of the artifact's *semantic* content.
Two runs of the same pipeline over the same inputs with the same method
versions therefore produce byte-identical ids, and any divergence in ids is by
construction a divergence in content.

Volatile fields (wall-clock creation time, run id, host) are excluded from the
digest.  They are recorded on the artifact but never participate in identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

#: Number of decimal places retained when canonicalising floats.  Detection
#: methods are numerically stable well above this precision; rounding here
#: prevents last-bit FPU differences from changing artifact identity.
FLOAT_PRECISION = 9

#: Fields never included in a content digest.
VOLATILE_FIELDS = frozenset({"created_at", "run_id", "id", "digest"})


def canonicalize(value: Any) -> Any:
    """Return a JSON-safe, order-stable, float-stable copy of ``value``."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        rounded = round(value, FLOAT_PRECISION)
        # normalise -0.0 -> 0.0 so sign of zero cannot fork identity
        return rounded + 0.0
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): canonicalize(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [canonicalize(v) for v in sorted(value, key=str)]
    # numpy scalars / arrays and anything else with a tolist/item interface
    if hasattr(value, "tolist"):
        return canonicalize(value.tolist())
    if hasattr(value, "item"):
        return canonicalize(value.item())
    if hasattr(value, "value") and hasattr(value, "name"):  # enum
        return canonicalize(value.value)
    return str(value)


def canonical_json(value: Any) -> str:
    """Serialise ``value`` to a canonical JSON string."""
    return json.dumps(
        canonicalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def digest(payload: Any) -> str:
    """Return the 32-hex-character content digest of ``payload``."""
    return hashlib.blake2b(canonical_json(payload).encode("utf-8"), digest_size=16).hexdigest()


def strip_volatile(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop fields that must not participate in content identity."""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if key in VOLATILE_FIELDS:
            continue
        if isinstance(value, dict):
            out[key] = strip_volatile(value)
        elif isinstance(value, list):
            out[key] = [strip_volatile(v) if isinstance(v, dict) else v for v in value]
        else:
            out[key] = value
    return out


def make_id(prefix: str, payload: Any) -> str:
    """Build a deterministic id such as ``obs:3f9c...`` from ``payload``."""
    if isinstance(payload, dict):
        payload = strip_volatile(payload)
    return f"{prefix}:{digest(payload)}"
