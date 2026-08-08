"""Emit machine-readable JSON Schema for every persisted PBI artifact type.

Run from the repository root::

    python schemas/generate.py

The schemas are generated from the Pydantic models rather than maintained by
hand, so they cannot drift from the code that enforces them.  ``_index.json``
lists every type with its epistemic level and derivation mode, which is the
part of PBI-SCHEMA-001 a reader most often wants without opening a model file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pbi.models import ARTIFACT_TYPES  # noqa: E402
from pbi.models.core import Sensor, Target  # noqa: E402

OUT_DIR = Path(__file__).parent


def generate() -> list[Path]:
    written: list[Path] = []
    index: dict[str, dict[str, object]] = {}

    for kind, cls in sorted(ARTIFACT_TYPES.items()):
        schema = cls.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"pbi-ref/schemas/{kind}.json"
        schema["x-pbi-kind"] = kind
        schema["x-pbi-epistemic-level"] = cls.LEVEL.value if cls.LEVEL else "LATERAL(max-input)"
        schema["x-pbi-derivation-mode"] = cls.MODE.value
        path = OUT_DIR / f"{kind}.json"
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        written.append(path)
        index[kind] = {
            "schema": path.name,
            "epistemic_level": schema["x-pbi-epistemic-level"],
            "derivation_mode": cls.MODE.value,
            "id_prefix": cls.ID_PREFIX,
            "docstring": (cls.__doc__ or "").strip().splitlines()[0]
            if cls.__doc__
            else "",
        }

    for cls in (Target, Sensor):
        schema = cls.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"pbi-ref/schemas/{cls.__name__}.json"
        schema["x-pbi-kind"] = cls.__name__
        schema["x-pbi-epistemic-level"] = "DECLARATION"
        path = OUT_DIR / f"{cls.__name__}.json"
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        written.append(path)
        index[cls.__name__] = {
            "schema": path.name,
            "epistemic_level": "DECLARATION",
            "derivation_mode": "NONE",
            "id_prefix": cls.__name__[:3].lower(),
            "docstring": "analyst declaration; carries no provenance and no confidence",
        }

    index_path = OUT_DIR / "_index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    written.append(index_path)
    return written


if __name__ == "__main__":
    for path in generate():
        print(path)
