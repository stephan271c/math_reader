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
    AuxCompilationResult,
    PreparedTexAnalysis,
    TexExtractionResult,
    compile_aux,
    finalize_tex_analysis,
    finalize_tex_directory,
    prepare_tex_source,
)


class PersistedTexSourceInvariantError(RuntimeError):
    """Raised when app-written arXiv source state cannot be processed safely."""


class OptionalTexSourceFailure(RuntimeError):
    """Expected malformed-source or optional-tool failure at the app boundary."""


_TEX_RESULT_CACHE_MAX_ENTRIES = 32

# ArxivDocumentSource is write-once for the lifetime of its document, so the
# document UUID identifies both the persisted archive and its cached analysis.


@dataclass(frozen=True, slots=True)
class _TexResultCacheKey:
    document_id: UUID
    aux_compilation_enabled: bool
    aux_timeout_seconds: float | None


_TEX_RESULT_CACHE: OrderedDict[_TexResultCacheKey, TexExtractionResult] = OrderedDict()
_PREPARED_TEX_CACHE: OrderedDict[UUID, PreparedTexAnalysis] = OrderedDict()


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


def _cached_prepared_tex(document_id: UUID) -> PreparedTexAnalysis | None:
    prepared = _PREPARED_TEX_CACHE.get(document_id)
    if prepared is not None:
        _PREPARED_TEX_CACHE.move_to_end(document_id)
    return prepared


def _remember_prepared_tex(document_id: UUID, prepared: PreparedTexAnalysis) -> None:
    _PREPARED_TEX_CACHE[document_id] = prepared
    _PREPARED_TEX_CACHE.move_to_end(document_id)
    while len(_PREPARED_TEX_CACHE) > _TEX_RESULT_CACHE_MAX_ENTRIES:
        _PREPARED_TEX_CACHE.popitem(last=False)


def _downloaded_source_archive(source: ArxivDocumentSource) -> bytes | None:
    """Return the immutable source archive when the import downloaded one."""

    if source.source_fetch_status in {"unavailable", "transient_failure"}:
        return None
    if source.source_fetch_status != "downloaded":
        raise PersistedTexSourceInvariantError(
            "Persisted arXiv source has an unsupported fetch status."
        )
    archive = source.source_archive
    if (
        archive is None
        or source.source_size is None
        or len(archive) != source.source_size
        or source.source_magic_type is None
        or source.source_sha256 is None
    ):
        raise PersistedTexSourceInvariantError(
            "Downloaded arXiv source provenance is incomplete or inconsistent."
        )
    return archive


def _extract_source_archive(
    source_archive: bytes,
    *,
    aux_compilation_enabled: bool,
    aux_timeout_seconds: float,
    cancellation_event: Event | None = None,
    prepared: PreparedTexAnalysis | None = None,
    prepared_capture: list[PreparedTexAnalysis] | None = None,
) -> TexExtractionResult:
    try:
        with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
            workspace = Path(raw_workspace)
            archive_path = workspace / "source-artifact"
            archive_path.write_bytes(source_archive)
            preparation = prepare_tex_source(
                archive_path,
                workspace,
                cached_analysis=prepared,
            )
            if isinstance(preparation, TexExtractionResult):
                return preparation
            if prepared is None and prepared_capture is not None:
                prepared_capture.append(preparation)
            return finalize_tex_directory(
                preparation,
                workspace / "source",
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

    prepared = _cached_prepared_tex(document_id)
    if prepared is not None and not aux_compilation_enabled:
        result = finalize_tex_analysis(prepared, AuxCompilationResult())
        _remember_tex_result(key, result)
        return result

    async with session_factory() as session:
        source = await ArxivDocumentSourceRepository(session).get(document_id)
        if source is None:
            return None
        source_archive = _downloaded_source_archive(source)
        if source_archive is None:
            return None

    # Archive inspection and optional AUX compilation are bounded blocking work.
    # A shielded worker plus an explicit event lets task cancellation reach the
    # subprocess group before this coroutine propagates CancelledError.
    cancellation_event = Event()
    prepared_capture: list[PreparedTexAnalysis] = []
    worker = asyncio.create_task(
        asyncio.to_thread(
            _extract_source_archive,
            source_archive,
            aux_compilation_enabled=aux_compilation_enabled,
            aux_timeout_seconds=aux_timeout_seconds,
            cancellation_event=cancellation_event,
            prepared=prepared,
            prepared_capture=prepared_capture,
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
        if prepared_capture:
            _remember_prepared_tex(document_id, prepared_capture[0])
        raise
    if prepared_capture:
        _remember_prepared_tex(document_id, prepared_capture[0])
    if _is_stable_cache_result(result, aux_compilation_enabled=aux_compilation_enabled):
        _remember_tex_result(key, result)
    return result


__all__ = [
    "OptionalTexSourceFailure",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
