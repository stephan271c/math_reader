"""Run OCR and persist the normalized source used by downstream alignment.

The provider-neutral parse contract normalizes OCR Markdown and matching block
text before this service builds or persists any offsets. That normalized
Markdown, the geometry-preserving block JSON, and source PDF bytes form the
provenance bundle reused by alignment, extraction, and RAG.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    OcrPublicationSourceStaleError,
)
from app.documents.alignment.rebuild import AlignmentIndexRebuilder
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
)
from app.documents.enums import DocumentStatus
from app.documents.repositories.documents import DocumentsRepository
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.ingestion.ocr_providers.contracts import (
    OcrParseResult,
    OcrProvider,
    OcrRawResult,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.pipeline import PipelineTaskOutcome
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    ObservedStageExceptionStatus,
    run_observed_stage,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment import AlignmentSourceUnsupportedError
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot

logger = logging.getLogger(__name__)


class OcrSourcePdfMissingError(ValueError):
    """Raised when OCR cannot start because the source PDF artifact is missing."""


@dataclass(frozen=True, slots=True)
class OcrSourcePdf:
    """Immutable original PDF bytes admitted for OCR."""

    payload: bytes


class DocumentOcrService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        provider: OcrProvider,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.provider = provider

    async def process_document(
        self,
        document_id: UUID,
        *,
        expected_generation_id: UUID,
        correlation: CorrelationSnapshot | None = None,
    ) -> PipelineTaskOutcome:
        recorder = self._stage_recorder(document_id, correlation)
        try:
            source_pdf = await self._load_source_pdf_preflight(
                document_id,
                expected_generation_id,
                recorder,
            )
            raw_result = await self._load_or_extract(
                document_id,
                expected_generation_id,
                source_pdf,
                recorder,
            )
            parse_result = await run_observed_stage(
                recorder=recorder,
                stage="normalize",
                completed_status="succeeded",
                operation=lambda: self.provider.normalize(raw_result),
            )
            await self._store_ocr_success_observed(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                parse_result=parse_result,
                source_pdf=source_pdf,
                recorder=recorder,
            )
        except DocumentPipelineDocumentMissing:
            return PipelineTaskOutcome.SKIPPED
        except DocumentPipelineGenerationStaleError:
            return PipelineTaskOutcome.SKIPPED_STALE_GENERATION
        except OcrPublicationSourceStaleError:
            return PipelineTaskOutcome.SKIPPED
        except Exception:
            await self._mark_failed(document_id, expected_generation_id)
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _load_or_extract(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
        source_pdf: OcrSourcePdf,
        recorder: PipelineStageRecorder,
    ) -> OcrRawResult:
        source_hash = sha256(source_pdf.payload).hexdigest()
        async with self.session_factory() as session:
            saved = await DocumentArtifactRepository(session).get_raw_ocr_result(
                document_id
            )
        if saved is not None:
            payload = json.loads(saved)
            if (
                payload["provider"] == self.provider.name
                and payload["source_sha256"] == source_hash
                and isinstance(payload["markdown"], str)
                and payload["markdown"].strip()
            ):
                await recorder.record(stage="raw_output", status="reused")
                return OcrRawResult(
                    markdown=payload["markdown"], blocks=payload["blocks"]
                )

        await self._ensure_runtime_observed(recorder)
        result = await self._parse_document_observed(source_pdf.payload, recorder)
        # Commit the unmodified response before normalization, alignment, or any
        # downstream work. A retry can reprocess it without running OCR again.
        payload = json.dumps(
            {
                "provider": self.provider.name,
                "source_sha256": source_hash,
                "markdown": result.markdown,
                "blocks": result.blocks,
            },
            ensure_ascii=True,
        )
        async with self.session_factory() as session:
            await DocumentPipelineStateService(session).require_current_generation(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
            )
            stored = await DocumentArtifactRepository(session).store_raw_ocr_result(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                source_pdf=source_pdf.payload,
                payload=payload,
            )
            if not stored:
                raise OcrPublicationSourceStaleError(
                    "OCR source changed before raw-output storage."
                )
            await session.commit()
        return result

    async def _load_source_pdf_preflight(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
        recorder: PipelineStageRecorder,
    ) -> OcrSourcePdf:
        # Loading the source PDF is a pipeline precondition, not an OCR stage.
        # Only failures are recorded here; successful loads should not appear in
        # the user-visible stage timeline.
        try:
            return await self._load_source_pdf(document_id, expected_generation_id)
        except (
            DocumentPipelineDocumentMissing,
            DocumentPipelineGenerationStaleError,
        ):
            raise
        except OcrSourcePdfMissingError as exc:
            await recorder.record(
                stage="precondition",
                status="failed",
                level="error",
                error_type=type(exc).__name__,
            )
            raise
        except Exception as exc:
            await recorder.record(
                stage="load_source_pdf",
                status="failed",
                level="error",
                error_type=type(exc).__name__,
            )
            raise

    def _stage_recorder(
        self,
        document_id: UUID,
        correlation: CorrelationSnapshot | None,
    ) -> PipelineStageRecorder:
        detail = self.settings.pipeline_diagnostic_detail
        return PipelineStageRecorder(
            DiagnosticRecorder(),
            detail=detail,
            document_id=document_id,
            correlation=correlation
            or CorrelationSnapshot(
                document_id=document_id,
                pipeline_phase="ocr",
            ),
            pipeline_phase="ocr",
            event_name_prefix="document_pipeline.ocr",
        )

    async def _ensure_runtime_observed(
        self,
        recorder: PipelineStageRecorder,
    ) -> None:
        if recorder.detail is PipelineDiagnosticDetail.OFF:
            await self.provider.ensure_ready(verify_generation=False)
            return
        stage = "runtime_ensure"
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            completed_status="ready",
            operation=lambda: self.provider.ensure_ready(verify_generation=False),
        )

    async def _parse_document_observed(
        self,
        source_pdf: bytes,
        recorder: PipelineStageRecorder,
    ) -> OcrRawResult:
        stage = "parse"
        return await run_observed_stage(
            recorder=recorder,
            stage=stage,
            completed_status="succeeded",
            operation=lambda: self.provider.parse_pdf(source_pdf),
        )

    async def _store_ocr_success_observed(
        self,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        parse_result: OcrParseResult,
        source_pdf: OcrSourcePdf,
        recorder: PipelineStageRecorder,
    ) -> None:
        if recorder.detail is PipelineDiagnosticDetail.OFF:
            await self._publish_ocr_with_alignment(
                document_id,
                expected_generation_id,
                parse_result.content,
                source_pdf,
                recorder,
            )
            return
        stage = "storage"
        await run_observed_stage(
            recorder=recorder,
            stage=stage,
            operation=lambda: self._publish_ocr_with_alignment(
                document_id,
                expected_generation_id,
                parse_result.content,
                source_pdf,
                recorder,
            ),
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineDocumentMissing,
                    status="skipped",
                ),
                ObservedStageExceptionStatus(
                    exception_type=DocumentPipelineGenerationStaleError,
                    status="skipped",
                ),
                ObservedStageExceptionStatus(
                    exception_type=OcrPublicationSourceStaleError,
                    status="skipped",
                ),
            ),
        )

    async def _load_source_pdf(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
    ) -> OcrSourcePdf:
        async with self.session_factory() as session:
            await DocumentPipelineStateService(session).require_current_generation(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
            )
            repository = DocumentsRepository(session)
            document = await repository.get_for_ocr_pdf_read(document_id)
            if document is None:
                raise DocumentPipelineDocumentMissing(
                    f"Document {document_id} was not found."
                )
            if document.artifact is None or document.artifact.source_pdf is None:
                raise OcrSourcePdfMissingError(
                    f"Document {document_id} does not have source PDF bytes."
                )
            return OcrSourcePdf(
                payload=document.artifact.source_pdf,
            )

    async def _publish_ocr_with_alignment(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
        content: CanonicalOcrContent,
        source_pdf: OcrSourcePdf,
        recorder: PipelineStageRecorder,
    ) -> bool:
        pdf_line_index = await asyncio.to_thread(
            build_pdf_line_index,
            source_pdf.payload,
        )
        alignment_observed = recorder.detail is not PipelineDiagnosticDetail.OFF
        alignment_start = 0.0
        async with self.session_factory() as session:
            source = AlignmentSourceSnapshot(
                pipeline_generation_id=expected_generation_id,
                content=content,
            )
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                source=source,
                pdf_line_index=pdf_line_index,
            )
            ocr_revision = await DocumentArtifactRepository(session).get_ocr_revision(
                document_id
            )
            if ocr_revision is None:
                raise OcrPublicationSourceStaleError(
                    f"OCR artifact for document {document_id} disappeared after "
                    "publication."
                )
            alignment_pages_available = False
            if alignment_observed:
                alignment_start = perf_counter()
                await recorder.record(
                    stage="alignment_build_or_replace",
                    status="started",
                )
            try:
                await AlignmentIndexRebuilder().rebuild_alignment_from_source(
                    source=AlignmentPageBuildSource(
                        document_id=document_id,
                        source=source,
                        pdf_line_index=pdf_line_index,
                        ocr_revision=ocr_revision,
                    ),
                    session=session,
                    commit_on_success=False,
                )
                alignment_pages_available = True
            except AlignmentSourceUnsupportedError as exc:
                if not alignment_observed:
                    logger.warning(
                        "Source does not support alignment for document %s; storing OCR without alignment.",
                        document_id,
                    )
                else:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="warning",
                        level="warning",
                        duration_ms=_duration_ms(alignment_start),
                        error_type=type(exc).__name__,
                    )
            except Exception as exc:
                # End the canonical transaction before emitting the failure signal.
                await session.rollback()
                if alignment_observed:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="failed",
                        level="error",
                        duration_ms=_duration_ms(alignment_start),
                        error_type=type(exc).__name__,
                    )
                raise
            else:
                if alignment_observed:
                    await recorder.record(
                        stage="alignment_build_or_replace",
                        status="completed",
                        duration_ms=_duration_ms(alignment_start),
                    )
            await session.commit()
            return alignment_pages_available

    async def _mark_failed(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
    ) -> None:
        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    DocumentStatus.failed,
                    expected_generation_id=(expected_generation_id),
                )
            except (
                DocumentPipelineDocumentMissing,
                DocumentPipelineGenerationStaleError,
            ):
                return
            await session.commit()


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))
