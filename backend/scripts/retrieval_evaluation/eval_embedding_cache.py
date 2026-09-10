"""Persistent float32 embedding cache for retrieval evaluations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
from typing import Literal


EmbeddingKind = Literal["passage", "query"]
_CACHE_KEY_VERSION = 1


@dataclass(frozen=True, slots=True)
class EmbeddingCacheSpec:
    """All device-independent inputs that define one embedding operation."""

    kind: EmbeddingKind
    model: str
    model_fingerprint: str
    sentence_transformers_version: str
    transformers_version: str
    backend: str
    backend_version: str
    prompt_name: str | None
    normalize_embeddings: bool = False
    truncate_dim: int | None = None
    precision: str = "float32"

    def cache_key(self, text: str) -> str:
        payload = {
            "cache_key_version": _CACHE_KEY_VERSION,
            "kind": self.kind,
            "model": self.model,
            "model_fingerprint": self.model_fingerprint,
            "sentence_transformers_version": self.sentence_transformers_version,
            "transformers_version": self.transformers_version,
            "backend": self.backend,
            "backend_version": self.backend_version,
            "prompt_name": self.prompt_name,
            "normalize_embeddings": self.normalize_embeddings,
            "truncate_dim": self.truncate_dim,
            "precision": self.precision,
            "output_value": "sentence_embedding",
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CachedEmbedding:
    cache_key: str
    kind: EmbeddingKind
    text_sha256: str
    vector: list[float]


class EmbeddingSqliteCache:
    """SQLite-backed cache with transactional, concurrent-safe writes."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def lookup(
        self,
        requests: Mapping[str, tuple[EmbeddingKind, str]],
    ) -> dict[str, list[float]]:
        """Return valid cached vectors keyed by the caller's request identifier."""

        if not requests or not self.path.exists():
            return {}
        keys_by_request = {
            request_id: cache_key for request_id, (_kind, cache_key) in requests.items()
        }
        request_ids_by_key: dict[str, list[str]] = {}
        for request_id, cache_key in keys_by_request.items():
            request_ids_by_key.setdefault(cache_key, []).append(request_id)

        rows: list[tuple[str, str, int, bytes]] = []
        with self._connect(create=False) as connection:
            if not _table_exists(connection, "embeddings"):
                return {}
            keys = tuple(request_ids_by_key)
            for offset in range(0, len(keys), 900):
                batch = keys[offset : offset + 900]
                rows.extend(
                    connection.execute(
                        "SELECT cache_key, kind, dimensions, vector "
                        "FROM embeddings WHERE cache_key IN "
                        f"({','.join('?' for _ in batch)})",
                        batch,
                    ).fetchall()
                )

        result: dict[str, list[float]] = {}
        for cache_key, stored_kind, dimensions, blob in rows:
            request_ids = request_ids_by_key[str(cache_key)]
            expected_kind = requests[request_ids[0]][0]
            if stored_kind != expected_kind:
                raise ValueError(
                    f"Embedding cache kind mismatch for key {cache_key}: "
                    f"expected {expected_kind}, found {stored_kind}"
                )
            vector = _decode_vector(blob, int(dimensions), cache_key=str(cache_key))
            for request_id in request_ids:
                result[request_id] = vector
        _validate_common_dimension(result.values(), source="cached")
        return result

    def store(self, entries: Iterable[CachedEmbedding]) -> None:
        """Atomically store vectors, preserving an existing concurrent writer's row."""

        prepared: list[tuple[str, str, str, int, bytes, str]] = []
        for entry in entries:
            vector = [float(value) for value in entry.vector]
            _validate_vector(vector, cache_key=entry.cache_key)
            prepared.append(
                (
                    entry.cache_key,
                    entry.kind,
                    entry.text_sha256,
                    len(vector),
                    struct.pack(f"<{len(vector)}f", *vector),
                    datetime.now(UTC).isoformat(),
                )
            )
        if not prepared:
            return
        batch_dimensions = {dimensions for _, _, _, dimensions, _, _ in prepared}
        if len(batch_dimensions) > 1:
            raise ValueError(
                f"Mixed computed embedding dimensions: {sorted(batch_dimensions)}"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect(create=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                """
                INSERT INTO embeddings (
                    cache_key, kind, text_sha256, dimensions, vector, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO NOTHING
                """,
                prepared,
            )
            connection.commit()

    def _connect(self, *, create: bool) -> sqlite3.Connection:
        if not create and not self.path.exists():
            raise FileNotFoundError(self.path)
        connection = sqlite3.connect(self.path, timeout=60)
        connection.execute("PRAGMA busy_timeout = 60000")
        if create:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK (kind IN ('passage', 'query')),
                    text_sha256 TEXT NOT NULL,
                    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.commit()
        return connection


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _decode_vector(blob: bytes, dimensions: int, *, cache_key: str) -> list[float]:
    if dimensions <= 0 or len(blob) != dimensions * 4:
        raise ValueError(
            f"Embedding cache dimension mismatch for key {cache_key}: "
            f"dimensions={dimensions}, bytes={len(blob)}"
        )
    vector = list(struct.unpack(f"<{dimensions}f", blob))
    _validate_vector(vector, cache_key=cache_key)
    return vector


def _validate_vector(vector: Sequence[float], *, cache_key: str) -> None:
    if not vector:
        raise ValueError(f"Embedding cache vector is empty for key {cache_key}")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError(f"Embedding cache vector is non-finite for key {cache_key}")


def _validate_common_dimension(
    vectors: Iterable[Sequence[float]],
    *,
    source: str,
) -> int | None:
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) > 1:
        raise ValueError(f"Mixed {source} embedding dimensions: {sorted(dimensions)}")
    return next(iter(dimensions), None)
