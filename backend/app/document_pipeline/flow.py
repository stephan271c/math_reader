"""Executable document pipeline transition graph."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.documents.enums import DocumentStatus
from app.ingestion.extraction_config_handoff import ExtractionConfigReferencePayload
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome


class PipelinePhase(StrEnum):
    OCR = "ocr"
    STATEMENT_EXTRACTION = "statement_extraction"
    RAG = "rag"


@dataclass(frozen=True, slots=True)
class PipelineTransitionContext:
    document_id: UUID
    correlation: CorrelationSnapshot
    extraction_config_reference: ExtractionConfigReferencePayload | None = None


@dataclass(frozen=True, slots=True)
class PipelineTransition:
    source: PipelinePhase
    target: PipelinePhase
    condition: Callable[[PipelineTransitionContext], bool]
    enqueue_failure_status: DocumentStatus


def _has_extraction_config(
    context: PipelineTransitionContext,
) -> bool:
    return context.extraction_config_reference is not None


def _always_continue(
    context: PipelineTransitionContext,
) -> bool:
    return True


DOCUMENT_PIPELINE_TRANSITIONS = (
    PipelineTransition(
        source=PipelinePhase.OCR,
        target=PipelinePhase.STATEMENT_EXTRACTION,
        condition=_has_extraction_config,
        enqueue_failure_status=DocumentStatus.statement_failed,
    ),
    PipelineTransition(
        source=PipelinePhase.STATEMENT_EXTRACTION,
        target=PipelinePhase.RAG,
        condition=_always_continue,
        enqueue_failure_status=DocumentStatus.indexing_failed,
    ),
)


class DocumentPipelineFlow:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def continue_after(
        self,
        phase: PipelinePhase | str,
        *,
        document_id: UUID | str,
        extraction_config_reference: ExtractionConfigReferencePayload | None = None,
        correlation: CorrelationSnapshot,
    ) -> PipelineTaskOutcome:
        resolved_phase = PipelinePhase(phase)
        context = PipelineTransitionContext(
            document_id=UUID(str(document_id)),
            extraction_config_reference=extraction_config_reference,
            correlation=correlation,
        )
        transitions = self._eligible_transitions(resolved_phase, context)
        if not transitions:
            return PipelineTaskOutcome.COMPLETED
        if len(transitions) > 1:
            raise RuntimeError(
                f"Pipeline phase {resolved_phase.value!r} has multiple eligible "
                "outgoing transitions."
            )

        transition = transitions[0]
        try:
            from app.document_pipeline.dispatch import async_enqueue_pipeline_phase

            await async_enqueue_pipeline_phase(
                transition.target,
                document_id=context.document_id,
                extraction_config_reference=context.extraction_config_reference,
                parent_request_id=context.correlation.parent_request_id,
            )
        except Exception:
            if not await self._mark_failed(
                context.document_id,
                transition.enqueue_failure_status,
            ):
                return PipelineTaskOutcome.SKIPPED
            raise
        return PipelineTaskOutcome.COMPLETED

    def _eligible_transitions(
        self,
        phase: PipelinePhase,
        context: PipelineTransitionContext,
    ) -> list[PipelineTransition]:
        return [
            transition
            for transition in DOCUMENT_PIPELINE_TRANSITIONS
            if transition.source == phase and transition.condition(context)
        ]

    async def _mark_failed(
        self,
        document_id: UUID,
        status: DocumentStatus,
    ) -> bool:
        async with self.session_factory() as session:
            try:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    status,
                )
            except DocumentPipelineDocumentMissing:
                return False
            await session.commit()
            return True
