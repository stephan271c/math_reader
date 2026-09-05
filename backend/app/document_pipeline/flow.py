"""Continuation rules for successful document pipeline phases.

This module decides whether a completed phase should enqueue a next phase.
Task bodies own work execution and the status changes inside each phase.
"""

from __future__ import annotations

from enum import StrEnum
import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.gateway import StatementPhasePublisher
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
)
from app.ingestion.extraction_config_handoff import ExtractionConfigReferencePayload
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.dispatch import PreparedRAGPhaseDispatcher


logger = logging.getLogger(__name__)


class PipelinePhase(StrEnum):
    """Phase names shared by task routing, lifecycle events, and transitions."""

    OCR = "ocr"
    STATEMENT_EXTRACTION = "statement_extraction"
    RAG = "rag"
    DOCUMENT_METADATA = "document_metadata"


class DocumentPipelineFlow:
    """Continue the pipeline after a phase reports successful completion.

    OCR-to-statement publication failures are made user-visible here. Prepared
    RAG publication owns its failure state at the durable dispatch boundary,
    where the current generation can be fenced by its reservation authority.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        statement_publisher: StatementPhasePublisher,
        prepared_rag_dispatcher: PreparedRAGPhaseDispatcher,
    ) -> None:
        self.session_factory = session_factory
        self.statement_publisher = statement_publisher
        self.prepared_rag_dispatcher = prepared_rag_dispatcher

    async def continue_after(
        self,
        phase: PipelinePhase | str,
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        extraction_config_reference: ExtractionConfigReferencePayload | None = None,
        correlation: CorrelationSnapshot,
    ) -> PipelineTaskOutcome:
        """Enqueue the fixed next phase, if any.

        Returns COMPLETED when the phase is terminal or enqueue succeeds. Returns
        SKIPPED only when the document disappears while recording enqueue failure.
        """

        resolved_phase = PipelinePhase(phase)
        if resolved_phase == PipelinePhase.STATEMENT_EXTRACTION:
            try:
                await self.prepared_rag_dispatcher.admit_prepared_handoff_and_dispatch(
                    document_id,
                    expected_generation_id=(expected_generation_id),
                    parent_request_id=correlation.parent_request_id,
                )
            except (
                DocumentPipelineDocumentMissing,
                DocumentPipelineGenerationStaleError,
            ):
                return PipelineTaskOutcome.SKIPPED
            return PipelineTaskOutcome.COMPLETED
        if resolved_phase != PipelinePhase.OCR or extraction_config_reference is None:
            return PipelineTaskOutcome.COMPLETED

        # Sibling admission/publication is independent of statement success.
        try:
            await self.statement_publisher.dispatch_metadata(
                document_id,
                extraction_config_reference,
                expected_generation_id=expected_generation_id,
                parent_request_id=correlation.parent_request_id,
            )
        except Exception:
            logger.warning(
                "Document metadata handoff failed for document %s.", document_id
            )

        try:
            await self.statement_publisher.dispatch_statements(
                document_id,
                extraction_config_reference,
                expected_generation_id=expected_generation_id,
                parent_request_id=correlation.parent_request_id,
            )
        except Exception:
            try:
                marked_failed = await self._mark_statement_handoff_failed(
                    document_id,
                    expected_generation_id,
                )
            except Exception:
                logger.warning(
                    "Failed to record %s handoff failure for document %s.",
                    PipelinePhase.STATEMENT_EXTRACTION.value,
                    document_id,
                )
            else:
                if not marked_failed:
                    return PipelineTaskOutcome.SKIPPED
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _mark_statement_handoff_failed(
        self,
        document_id: UUID,
        expected_generation_id: UUID,
    ) -> bool:
        """Mark statement publication failure; False means the document is gone."""

        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(
                    session
                ).mark_statement_handoff_failed(
                    document_id=document_id,
                    expected_generation_id=expected_generation_id,
                )
            except (
                DocumentPipelineDocumentMissing,
                DocumentPipelineGenerationStaleError,
            ):
                return False
            await session.commit()
            return True
