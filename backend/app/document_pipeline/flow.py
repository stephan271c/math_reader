"""Transition graph for successful document pipeline phases.

This module decides whether a completed phase should enqueue a next phase.
Task bodies own work execution and the status changes inside each phase.
"""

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
    """Phase names shared by task routing, lifecycle events, and transitions."""

    OCR = "ocr"
    STATEMENT_EXTRACTION = "statement_extraction"
    RAG = "rag"


@dataclass(frozen=True, slots=True)
class PipelineTransitionContext:
    """Immutable inputs used to test transition eligibility and enqueue work."""

    document_id: UUID
    correlation: CorrelationSnapshot
    extraction_config_reference: ExtractionConfigReferencePayload | None = None


@dataclass(frozen=True, slots=True)
class PipelineTransition:
    """A directed phase edge plus the status used if target dispatch fails."""

    source: PipelinePhase
    target: PipelinePhase
    condition: Callable[[PipelineTransitionContext], bool]
    enqueue_failure_status: DocumentStatus


def _has_extraction_config(
    context: PipelineTransitionContext,
) -> bool:
    return context.extraction_config_reference is not None


# OCR can be a standalone operation; statement extraction only follows when the
# request supplied a config reference that can survive Celery serialization.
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
        condition=lambda _context: True,
        enqueue_failure_status=DocumentStatus.indexing_failed,
    ),
)


class DocumentPipelineFlow:
    """Continue the pipeline after a phase reports successful completion.

    Dispatch failures are made user-visible by marking the target phase's
    failure status, then re-raised so lifecycle observability records failure.
    """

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
        """Enqueue the sole eligible next phase, if any.

        Returns COMPLETED when the phase is terminal or enqueue succeeds. Returns
        SKIPPED only when the document disappears while recording enqueue failure.
        """

        resolved_phase = PipelinePhase(phase)
        context = PipelineTransitionContext(
            document_id=UUID(str(document_id)),
            extraction_config_reference=extraction_config_reference,
            correlation=correlation,
        )
        transitions = [
            transition
            for transition in DOCUMENT_PIPELINE_TRANSITIONS
            if transition.source == resolved_phase and transition.condition(context)
        ]
        if not transitions:
            return PipelineTaskOutcome.COMPLETED
        if len(transitions) > 1:
            # Multiple outgoing edges would make failure-status ownership ambiguous.
            raise RuntimeError(
                f"Pipeline phase {resolved_phase.value!r} has multiple eligible "
                "outgoing transitions."
            )

        transition = transitions[0]
        try:
            # Imported lazily because dispatch imports the concrete Celery tasks.
            from app.document_pipeline.dispatch import async_enqueue_pipeline_phase

            await async_enqueue_pipeline_phase(
                transition.target,
                document_id=context.document_id,
                extraction_config_reference=context.extraction_config_reference,
                parent_request_id=context.correlation.parent_request_id,
                session_factory=self.session_factory,
            )
        except Exception:
            # The source phase succeeded; if handoff fails, expose the target
            # phase as failed before preserving the original dispatch exception.
            if not await self._mark_failed(
                context.document_id,
                transition.enqueue_failure_status,
            ):
                return PipelineTaskOutcome.SKIPPED
            raise
        return PipelineTaskOutcome.COMPLETED

    async def _mark_failed(
        self,
        document_id: UUID,
        status: DocumentStatus,
    ) -> bool:
        """Mark a transition handoff failure; False means the document is gone."""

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
