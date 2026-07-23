"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import tempfile
from threading import Event
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository
from doc_processing.tex_source import (
    TEX_EXTRACTION_SCHEMA_VERSION,
    TexExtractionResult,
    compile_aux,
    extract_tex_source,
)
from doc_processing.arxiv import normalize_arxiv_reference


class PersistedTexSourceInvariantError(RuntimeError):
    """Raised when app-written arXiv source state cannot be processed safely."""


class OptionalTexSourceFailure(RuntimeError):
    """Expected malformed-source or optional-tool failure at the app boundary."""


_COMPILABLE_SOURCE_MAGIC_TYPES = frozenset({"gzip_tar", "tar", "gzip_tex", "tex"})
_SHA256_LENGTH = 64
_TEX_RESULT_CACHE_MAX_ENTRIES = 32
# These identities deliberately version the parser and fixed AUX policy represented
# by a cached result. A deployment restart naturally discards older entries.
_TEX_PARSER_IDENTITY = "canonical-tex-parser-v1"
_AUX_POLICY_IDENTITY = "trusted-arxiv-local-v4"


@dataclass(frozen=True, slots=True)
class _TexResultCacheKey:
    document_id: UUID
    aux_compilation_enabled: bool
    aux_timeout_seconds: float | None
    schema_version: int
    parser_identity: str
    aux_policy_identity: str | None


_TEX_RESULT_CACHE: OrderedDict[_TexResultCacheKey, TexExtractionResult] = OrderedDict()


def _cache_key(
    document_id: UUID,
    *,
    aux_compilation_enabled: bool,
    aux_timeout_seconds: float,
) -> _TexResultCacheKey:
    return _TexResultCacheKey(
        document_id=document_id,
        aux_compilation_enabled=aux_compilation_enabled,
        aux_timeout_seconds=aux_timeout_seconds if aux_compilation_enabled else None,
        schema_version=TEX_EXTRACTION_SCHEMA_VERSION,
        parser_identity=_TEX_PARSER_IDENTITY,
        aux_policy_identity=(_AUX_POLICY_IDENTITY if aux_compilation_enabled else None),
    )


def _cached_tex_result(key: _TexResultCacheKey) -> TexExtractionResult | None:
    result = _TEX_RESULT_CACHE.get(key)
    if result is not None:
        _TEX_RESULT_CACHE.move_to_end(key)
    return result


def _is_stable_cache_result(
    result: TexExtractionResult, *, aux_compilation_enabled: bool
) -> bool:
    if not aux_compilation_enabled:
        return True
    # Every enabled non-success outcome is retried: even an unavailable runtime or
    # target posture can change while this long-lived API process remains alive.
    return result.aux.status == "available"


def _remember_tex_result(key: _TexResultCacheKey, result: TexExtractionResult) -> None:
    _TEX_RESULT_CACHE[key] = result
    _TEX_RESULT_CACHE.move_to_end(key)
    while len(_TEX_RESULT_CACHE) > _TEX_RESULT_CACHE_MAX_ENTRIES:
        _TEX_RESULT_CACHE.popitem(last=False)


def _canonical_downloaded_source_archive(source: ArxivDocumentSource) -> bytes | None:
    """Return bytes only for complete, exact-version canonical arXiv provenance."""

    if source.source_fetch_status != "downloaded":
        return None

    try:
        exact = normalize_arxiv_reference(f"{source.base_id}v{source.resolved_version}")
    except ValueError as exc:
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance has an invalid exact identity."
        ) from exc
    if (
        exact.requested_version is None
        or source.resolved_arxiv_id != exact.requested_id
        or source.abstract_url != exact.abstract_url
        or source.pdf_url != exact.pdf_url
        or source.source_url != exact.source_url
        or (
            source.requested_version is not None
            and source.requested_version != exact.requested_version
        )
    ):
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance is not canonical and exact-versioned."
        )

    payload = source.source_archive
    if (
        payload is None
        or source.source_size != len(payload)
        or not isinstance(source.source_sha256, str)
        or len(source.source_sha256) != _SHA256_LENGTH
        or any(
            character not in "0123456789abcdef" for character in source.source_sha256
        )
        or source.source_magic_type not in _COMPILABLE_SOURCE_MAGIC_TYPES
    ):
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance is incomplete or inconsistent."
        )
    return payload


def _extract_source_archive(
    source_archive: bytes,
    *,
    aux_compilation_enabled: bool,
    aux_timeout_seconds: float,
    cancellation_event: Event | None = None,
) -> TexExtractionResult:
    try:
        with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
            workspace = Path(raw_workspace)
            archive_path = workspace / "source-artifact"
            archive_path.write_bytes(source_archive)
            return extract_tex_source(
                archive_path,
                workspace,
                aux_compiler=(
                    partial(
                        compile_aux,
                        timeout_seconds=aux_timeout_seconds,
                        cancellation_event=cancellation_event,
                    )
                    if aux_compilation_enabled
                    else None
                ),
            )
    except OSError as exc:
        raise OptionalTexSourceFailure(
            f"optional TeX source processing failed: {type(exc).__name__}"
        ) from exc


async def load_document_tex_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    aux_compilation_enabled: bool = True,
    aux_timeout_seconds: float = 45.0,
) -> TexExtractionResult | None:
    """Return typed source facts, or ``None`` for ordinary PDF-only documents."""

    key = _cache_key(
        document_id,
        aux_compilation_enabled=aux_compilation_enabled,
        aux_timeout_seconds=aux_timeout_seconds,
    )
    cached = _cached_tex_result(key)
    if cached is not None:
        return cached

    async with session_factory() as session:
        source = await ArxivDocumentSourceRepository(session).get(document_id)
        if source is None:
            return None
        source_archive = _canonical_downloaded_source_archive(source)
        if source_archive is None:
            return None

    # Archive inspection and optional AUX compilation are bounded blocking work.
    # A shielded worker plus an explicit event lets task cancellation reach the
    # subprocess group before this coroutine propagates CancelledError.
    cancellation_event = Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            _extract_source_archive,
            source_archive,
            aux_compilation_enabled=aux_compilation_enabled,
            aux_timeout_seconds=aux_timeout_seconds,
            cancellation_event=cancellation_event,
        )
    )
    try:
        result = await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancellation_event.set()
        while not worker.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(worker)
        if not worker.cancelled():
            with suppress(Exception):
                worker.result()
        raise
    if _is_stable_cache_result(result, aux_compilation_enabled=aux_compilation_enabled):
        _remember_tex_result(key, result)
    return result


__all__ = [
    "OptionalTexSourceFailure",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
