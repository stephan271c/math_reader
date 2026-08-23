"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
import re
import tempfile
from threading import Event
from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.documents.models import DocumentTexSourceCheckpoint
from doc_processing.tex_source import (
    TexExtractionResult,
    extract_tex_source,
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
) -> TexExtractionResult:
    try:
        with tempfile.TemporaryDirectory(prefix="math-reader-tex-") as raw_workspace:
            workspace = Path(raw_workspace)
            archive_path = workspace / "source-artifact"
            archive_path.write_bytes(source_archive)
            return _usable_tex_result(
                extract_tex_source(
                    archive_path,
                    workspace,
                    compiler_session_enabled=aux_compilation_enabled,
                    compiler_timeout_seconds=aux_timeout_seconds,
                    cancellation_event=cancellation_event,
                )
            )
    except OSError as exc:
        raise OptionalTexSourceFailure("source_processing_io") from exc


async def load_document_tex_result(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    expected_generation_id: UUID | None = None,
    aux_compilation_enabled: bool = True,
    aux_timeout_seconds: float = 45.0,
) -> TexExtractionResult | None:
    """Return typed source facts, or ``None`` for ordinary PDF-only documents."""

    async with session_factory() as session:
        source_archive = None
        if expected_generation_id is not None:
            source_archive = await session.scalar(
                select(DocumentTexSourceCheckpoint.source_archive).where(
                    DocumentTexSourceCheckpoint.document_id == document_id,
                    DocumentTexSourceCheckpoint.pipeline_generation_id
                    == expected_generation_id,
                    DocumentTexSourceCheckpoint.expires_at > datetime.now(UTC),
                )
            )
            if source_archive is None:
                return None
        else:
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
            # The worker translates the event into a private compiler-session
            # control-flow exception after process cleanup.  The owning async
            # task still propagates its original ``CancelledError``.
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(worker)
        if not worker.cancelled():
            with suppress(Exception):
                worker.result()
        raise
    return result


__all__ = [
    "OptionalTexSourceFailure",
    "OptionalTexSourceFailureReason",
    "PersistedTexSourceInvariantError",
    "load_document_tex_result",
]
