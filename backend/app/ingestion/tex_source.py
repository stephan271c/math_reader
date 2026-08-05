"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
import tempfile
from threading import Event
from typing import Literal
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


OptionalTexSourceFailureReason = Literal[
    "invalid_source",
    "unavailable_source",
    "source_processing_io",
]

_OPTIONAL_TEX_SOURCE_FAILURE_REASONS = frozenset(
    {"invalid_source", "unavailable_source", "source_processing_io"}
)
_SAFE_DIAGNOSTIC_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_MAX_OPTIONAL_FAILURE_DIAGNOSTIC_CODES = 8
_DEGRADABLE_INVALID_SOURCE_CODES = frozenset(
    {
        "archive_invalid",  # Transitional pre-classification producer.
        "archive_malformed",
    }
)


class OptionalTexSourceFailure(RuntimeError):
    """A classified optional-source limitation safe for OCR-only fallback.

    The reason and diagnostic codes are deliberately bounded machine tokens.
    Arbitrary parser exceptions must not be wrapped in this type: in particular,
    contract and span ``ValueError`` instances remain fatal to the owning task.
    """

    def __init__(
        self,
        reason: OptionalTexSourceFailureReason,
        *,
        source_status: Literal["invalid", "unavailable"] | None = None,
        diagnostic_codes: tuple[str, ...] = (),
    ) -> None:
        if reason not in _OPTIONAL_TEX_SOURCE_FAILURE_REASONS:
            raise ValueError("unknown optional TeX source failure reason")
        expected_status = {
            "invalid_source": "invalid",
            "unavailable_source": "unavailable",
            "source_processing_io": None,
        }[reason]
        if source_status != expected_status:
            raise ValueError(
                "optional TeX source failure reason disagrees with source status"
            )
        if (
            len(diagnostic_codes) > _MAX_OPTIONAL_FAILURE_DIAGNOSTIC_CODES
            or len(set(diagnostic_codes)) != len(diagnostic_codes)
            or any(
                not isinstance(code, str)
                or _SAFE_DIAGNOSTIC_CODE_RE.fullmatch(code) is None
                for code in diagnostic_codes
            )
        ):
            raise ValueError("optional TeX source diagnostic codes are invalid")
        self.reason = reason
        self.source_status = source_status
        self.diagnostic_codes = diagnostic_codes
        super().__init__(f"optional TeX source processing degraded: {reason}")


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


def _usable_tex_result(result: TexExtractionResult) -> TexExtractionResult:
    """Admit usable TeX facts or classify a typed source-only degradation."""

    if result.status in {"available", "partial"}:
        return result
    diagnostic_codes = tuple(
        dict.fromkeys(diagnostic.code for diagnostic in result.diagnostics)
    )[:_MAX_OPTIONAL_FAILURE_DIAGNOSTIC_CODES]
    if result.status == "invalid":
        if not diagnostic_codes or any(
            code not in _DEGRADABLE_INVALID_SOURCE_CODES for code in diagnostic_codes
        ):
            raise PersistedTexSourceInvariantError(
                "TeX source materialization was rejected by a strict boundary."
            )
        raise OptionalTexSourceFailure(
            "invalid_source",
            source_status="invalid",
            diagnostic_codes=diagnostic_codes,
        )
    if result.status == "unavailable":
        raise OptionalTexSourceFailure(
            "unavailable_source",
            source_status="unavailable",
            diagnostic_codes=diagnostic_codes,
        )
    raise ValueError("TeX extraction returned an unsupported status")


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
                return _usable_tex_result(preparation)
            if prepared is None and prepared_capture is not None:
                prepared_capture.append(preparation)
            return _usable_tex_result(
                finalize_tex_directory(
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
            )
    except OSError as exc:
        raise OptionalTexSourceFailure("source_processing_io") from exc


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
        result = _usable_tex_result(
            finalize_tex_analysis(prepared, AuxCompilationResult())
        )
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
    "OptionalTexSourceFailureReason",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
