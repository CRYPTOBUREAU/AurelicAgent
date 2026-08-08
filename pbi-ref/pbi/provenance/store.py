"""Append-only artifact store.

The immutability requirement (PBI-ARCH-001 §7) is enforced by the database,
not by the calling code: SQLite triggers raise on any ``UPDATE`` or ``DELETE``
against the artifact table.  A developer who decides to "just fix" an
observation gets an exception from the storage layer regardless of which
module they are writing in.

Writes are idempotent by construction.  Ids are content digests, so writing
the same artifact twice is a no-op, and writing *different* content under an
existing id is impossible unless the digest function is broken — which is
itself checked on insert.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

from ..errors import ImmutabilityViolation, PBIError
from ..ids import strip_volatile
from ..models import (
    ARTIFACT_TYPES,
    Artifact,
    NormalizedObservation,
    Observation,
    ObservationInvalidation,
    Sensor,
    Target,
)

A = TypeVar("A", bound=Artifact)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    level        TEXT NOT NULL,
    target_id    TEXT,
    created_at   REAL NOT NULL,
    run_id       TEXT,
    body         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_kind ON artifacts(kind);
CREATE INDEX IF NOT EXISTS idx_artifacts_target ON artifacts(target_id);

CREATE TABLE IF NOT EXISTS edges (
    child_id  TEXT NOT NULL,
    parent_id TEXT NOT NULL,
    role      TEXT NOT NULL,
    PRIMARY KEY (child_id, parent_id, role)
);
CREATE INDEX IF NOT EXISTS idx_edges_parent ON edges(parent_id);

-- Targets and sensors are declarations, not findings: they carry no
-- provenance chain and no confidence, so they are kept out of the artifact
-- table.  They are still append-only.
CREATE TABLE IF NOT EXISTS entities (
    id   TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    body TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS entities_no_update
BEFORE UPDATE ON entities
BEGIN
    SELECT RAISE(ABORT, 'entity declarations are append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS entities_no_delete
BEFORE DELETE ON entities
BEGIN
    SELECT RAISE(ABORT, 'entity declarations are append-only: DELETE is forbidden');
END;

CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    note       TEXT
);

CREATE TRIGGER IF NOT EXISTS artifacts_no_update
BEFORE UPDATE ON artifacts
BEGIN
    SELECT RAISE(ABORT, 'artifacts are append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS artifacts_no_delete
BEFORE DELETE ON artifacts
BEGIN
    SELECT RAISE(ABORT, 'artifacts are append-only: DELETE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS edges_no_update
BEFORE UPDATE ON edges
BEGIN
    SELECT RAISE(ABORT, 'provenance edges are append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS edges_no_delete
BEFORE DELETE ON edges
BEGIN
    SELECT RAISE(ABORT, 'provenance edges are append-only: DELETE is forbidden');
END;
"""


class ArtifactStore:
    """A durable, append-only home for artifacts and their provenance edges."""

    def __init__(self, path: str | Path = ":memory:", run_id: str | None = None) -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.conn.execute(
            "INSERT OR IGNORE INTO runs (run_id, started_at, note) VALUES (?, ?, ?)",
            (self.run_id, time.time(), None),
        )
        self.conn.commit()

    # -- writing -----------------------------------------------------------

    def put(self, artifact: Artifact) -> Artifact:
        """Insert ``artifact``.  Re-inserting identical content is a no-op."""
        body = artifact.model_dump_json()
        row = self.conn.execute(
            "SELECT body FROM artifacts WHERE id = ?", (artifact.id,)
        ).fetchone()
        if row is not None:
            # Ids are content digests, so an id collision with different content
            # would mean the digest is broken.  Volatile fields (wall-clock time,
            # run id) never participate in identity and are allowed to differ:
            # the first write of a given content wins, and re-deriving the same
            # artifact later is a no-op rather than an error.
            if strip_volatile(json.loads(row["body"])) != strip_volatile(json.loads(body)):
                raise ImmutabilityViolation(
                    f"digest collision or non-deterministic serialisation for {artifact.id}"
                )
            return artifact

        target_id = getattr(artifact, "target_id", None)
        self.conn.execute(
            "INSERT INTO artifacts (id, kind, level, target_id, created_at, run_id, body) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                artifact.id,
                artifact.kind,
                artifact.level.value,
                target_id,
                artifact.created_at,
                self.run_id,
                body,
            ),
        )
        for ref in artifact.provenance.inputs:
            self.conn.execute(
                "INSERT OR IGNORE INTO edges (child_id, parent_id, role) VALUES (?, ?, ?)",
                (artifact.id, ref.id, ref.role),
            )
        self.conn.commit()
        return artifact

    def put_many(self, artifacts: Iterable[Artifact]) -> list[Artifact]:
        return [self.put(a) for a in artifacts]

    # -- reading -----------------------------------------------------------

    def get(self, artifact_id: str) -> Artifact:
        row = self.conn.execute(
            "SELECT kind, body FROM artifacts WHERE id = ?", (artifact_id,)
        ).fetchone()
        if row is None:
            raise PBIError(f"unknown artifact: {artifact_id}")
        return self._rehydrate(row["kind"], row["body"])

    def try_get(self, artifact_id: str) -> Artifact | None:
        try:
            return self.get(artifact_id)
        except PBIError:
            return None

    def of_kind(self, kind: type[A] | str, target_id: str | None = None) -> list[A]:
        name = kind if isinstance(kind, str) else kind.KIND
        sql = "SELECT kind, body FROM artifacts WHERE kind = ?"
        params: list[Any] = [name]
        if target_id is not None:
            sql += " AND target_id = ?"
            params.append(target_id)
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, params).fetchall()
        return [self._rehydrate(r["kind"], r["body"]) for r in rows]  # type: ignore[misc]

    def all(self) -> Iterator[Artifact]:
        for row in self.conn.execute("SELECT kind, body FROM artifacts ORDER BY id"):
            yield self._rehydrate(row["kind"], row["body"])

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) AS c FROM artifacts").fetchone()["c"])

    def children_of(self, artifact_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT child_id FROM edges WHERE parent_id = ? ORDER BY child_id", (artifact_id,)
        ).fetchall()
        return [r["child_id"] for r in rows]

    def parents_of(self, artifact_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT parent_id FROM edges WHERE child_id = ? ORDER BY parent_id", (artifact_id,)
        ).fetchall()
        return [r["parent_id"] for r in rows]

    # -- entity declarations ----------------------------------------------

    def put_entity(self, entity: Target | Sensor) -> Target | Sensor:
        self.conn.execute(
            "INSERT OR IGNORE INTO entities (id, kind, body) VALUES (?, ?, ?)",
            (entity.id, type(entity).__name__, entity.model_dump_json()),
        )
        self.conn.commit()
        return entity

    def entities_of_kind(self, kind: str) -> list[Target | Sensor]:
        cls = {"Target": Target, "Sensor": Sensor}[kind]
        rows = self.conn.execute(
            "SELECT body FROM entities WHERE kind = ? ORDER BY id", (kind,)
        ).fetchall()
        return [cls.model_validate_json(r["body"]) for r in rows]

    def targets(self) -> list[Target]:
        return self.entities_of_kind("Target")  # type: ignore[return-value]

    def sensors(self) -> dict[str, Sensor]:
        return {s.id: s for s in self.entities_of_kind("Sensor")}  # type: ignore[misc]

    # -- observation validity ---------------------------------------------

    def effective_observations(self, target_id: str | None = None) -> list[Observation]:
        """Observations minus those an invalidation record excludes.

        The invalidated observations are still present in the store and still
        readable through :meth:`get`; this method only applies the exclusions
        at read time, which is what keeps the raw history reconstructable.
        """
        invalidated = {
            inv.observation_id for inv in self.of_kind(ObservationInvalidation)
        }
        obs = [
            o
            for o in self.of_kind(Observation, target_id=target_id)
            if o.id not in invalidated
        ]
        return sorted(obs, key=lambda o: (o.timestamp, o.id))

    def analysis_observations(self, target_id: str | None = None) -> list[Observation]:
        """The O0 layer the analytical stages should consume.

        Normalised observations when they exist, raw ones otherwise, with any
        record excluded whose *source* was invalidated — an invalidation of a
        raw record propagates to everything that restates it.
        """
        invalidated = {inv.observation_id for inv in self.of_kind(ObservationInvalidation)}
        normalized = self.of_kind(NormalizedObservation, target_id=target_id)
        if normalized:
            kept: list[Observation] = [
                n
                for n in normalized
                if n.id not in invalidated and n.source_observation_id not in invalidated
            ]
            return sorted(kept, key=lambda o: (o.timestamp, o.id))
        return self.effective_observations(target_id)

    def invalidations(self) -> list[ObservationInvalidation]:
        return self.of_kind(ObservationInvalidation)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _rehydrate(kind: str, body: str) -> Artifact:
        cls = ARTIFACT_TYPES.get(kind)
        if cls is None:
            raise PBIError(f"no registered model for artifact kind {kind!r}")
        return cls.model_validate_json(body)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ArtifactStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
