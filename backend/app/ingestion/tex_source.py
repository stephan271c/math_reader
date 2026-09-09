"""Load the optional persisted arXiv source into the typed TeX pipeline."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
import re
import tempfile
from threading import Event
from typing import Literal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.admission import ArxivRequestGate
from app.arxiv.client import ArxivClient, build_httpx_client
from app.arxiv.models import ArxivDocumentSource
from app.core.config import Settings, get_settings
from app.db.upsert import postgres_upsert_insert
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentTexSourceCheckpoint
from core.digests import canonical_json_sha256
from doc_processing.arxiv import (
    ArxivIdentifier,
    ArxivSourceFetch,
    ArxivSourceStatus,
)
from doc_processing.tex_source import (
    TexExtractionResult,
    extract_tex_source,
)
from doc_processing.tex_source.compiler_execution import TexExecutionBackend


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
_TEX_CHECKPOINT_ADMITTED_STATUSES = frozenset(
    {
        DocumentStatus.ocr_pending,
        DocumentStatus.ocr_ready,
        DocumentStatus.statements_pending,
        DocumentStatus.statement_failed,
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
    execution_backend: TexExecutionBackend | None = None,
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
                    execution_backend=execution_backend,
                )
            )
    except OSError as exc:
        raise OptionalTexSourceFailure("source_processing_io") from exc


async def fetch_arxiv_source_once(
    identifier: ArxivIdentifier,
    *,
    settings: Settings,
) -> ArxivSourceFetch:
    """Run one bounded, directly owned source request for an exact identity."""

    http_client = build_httpx_client(settings)
    try:
        return await ArxivClient(
            http_client,
            settings,
            metadata_request_gate=ArxivRequestGate(),
        ).fetch_source_once(identifier)
    finally:
        await http_client.aclose()


async def _require_checkpoint_authority(
    session: AsyncSession,
    *,
    document_id: UUID,
    expected_generation_id: UUID,
    expected_task_id: str | None,
    lock: bool = False,
) -> Document:
    state = DocumentPipelineStateService(session)
    if expected_task_id is None:
        return await state.require_current_generation(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            lock=lock,
        )
    return await state.require_statement_extraction_owner(
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        expected_task_id=expected_task_id,
        lock=lock,
    )


async def stage_document_tex_source_checkpoint(
    session: AsyncSession,
    *,
    document_id: UUID,
    expected_generation_id: UUID,
    source: ArxivSourceFetch,
    expected_task_id: str | None = None,
    retention: timedelta = timedelta(hours=24),
) -> bool:
    """Publish downloaded source only for one current admitted generation."""

    if retention <= timedelta(0):
        raise ValueError("TeX checkpoint retention must be positive.")
    if source.status is not ArxivSourceStatus.downloaded:
        return False
    if source.payload is None or source.magic_type is None or source.sha256 is None:
        raise ValueError("Downloaded TeX source outcome is incomplete.")

    document = await _require_checkpoint_authority(
        session,
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        expected_task_id=expected_task_id,
        lock=True,
    )
    if document.status not in _TEX_CHECKPOINT_ADMITTED_STATUSES:
        raise ValueError("TeX checkpoint requires an admitted processing generation.")
    values = {
        "input_fingerprint": canonical_json_sha256(
            {
                "source_sha256": source.sha256,
                "source_magic_type": source.magic_type.value,
            },
            ensure_ascii=False,
        ),
        "source_archive": source.payload,
        "source_magic_type": source.magic_type.value,
        "expires_at": datetime.now(UTC) + retention,
    }
    statement = postgres_upsert_insert(DocumentTexSourceCheckpoint).values(
        document_id=document_id,
        pipeline_generation_id=expected_generation_id,
        **values,
    )
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[
                DocumentTexSourceCheckpoint.__table__.c.document_id,
                DocumentTexSourceCheckpoint.__table__.c.pipeline_generation_id,
            ],
            set_={key: getattr(statement.excluded, key) for key in values},
        )
    )
    await session.flush()
    return True


async def extract_document_tex(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    expected_generation_id: UUID | None = None,
    expected_task_id: str | None = None,
    settings: Settings | None = None,
    checkpoint_retention: timedelta | None = None,
    aux_compilation_enabled: bool = True,
    aux_timeout_seconds: float = 45.0,
    execution_backend: TexExecutionBackend | None = None,
) -> TexExtractionResult | None:
    """Acquire and checkpoint source as needed, then extract typed TeX facts.

    Extraction may compile AUX evidence; ordinary PDF-only documents return ``None``.
    """

    async with session_factory() as session:
        generation_id = expected_generation_id
        if generation_id is None:
            generation_id = await session.scalar(
                select(Document.pipeline_generation_id).where(
                    Document.id == document_id
                )
            )
        if generation_id is None:
            return None
        await _require_checkpoint_authority(
            session,
            document_id=document_id,
            expected_generation_id=generation_id,
            expected_task_id=expected_task_id,
            lock=True,
        )
        source_archive = await session.scalar(
            select(DocumentTexSourceCheckpoint.source_archive).where(
                DocumentTexSourceCheckpoint.document_id == document_id,
                DocumentTexSourceCheckpoint.pipeline_generation_id == generation_id,
                DocumentTexSourceCheckpoint.expires_at > datetime.now(UTC),
            )
        )
        if source_archive is None:
            identity = await session.get(ArxivDocumentSource, document_id)
            identifier = None if identity is None else identity.identifier

    if source_archive is None:
        if identifier is None:
            return None
        fetch_settings = settings or get_settings()
        source = await fetch_arxiv_source_once(identifier, settings=fetch_settings)
        if source.status is not ArxivSourceStatus.downloaded:
            diagnostic_codes = (
                (source.diagnostic,)
                if _SAFE_DIAGNOSTIC_CODE_RE.fullmatch(source.diagnostic) is not None
                else ()
            )
            raise OptionalTexSourceFailure(
                "unavailable_source",
                source_status="unavailable",
                diagnostic_codes=diagnostic_codes,
            )
        retention = checkpoint_retention or timedelta(
            hours=fetch_settings.processing_checkpoint_retention_hours
        )
        async with session_factory() as session:
            await stage_document_tex_source_checkpoint(
                session,
                document_id=document_id,
                expected_generation_id=generation_id,
                expected_task_id=expected_task_id,
                source=source,
                retention=retention,
            )
            await session.commit()
        assert source.payload is not None
        source_archive = source.payload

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
            execution_backend=execution_backend,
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
    "fetch_arxiv_source_once",
    "extract_document_tex",
    "stage_document_tex_source_checkpoint",
]
