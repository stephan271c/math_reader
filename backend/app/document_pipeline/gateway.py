"""Application port for publishing document-pipeline Celery work."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionConfigReference,
)
from app.document_pipeline.publication import EnqueuedPipelineTask


class ExtractionPhasePublisher(Protocol):
    """Publish OCR and statement work for extraction-config handoffs."""

    async def dispatch_ocr(
        self,
        document_id: UUID,
        extraction_config_reference: ExtractionConfigReference | None,
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask: ...

    async def dispatch_statements(
        self,
        document_id: UUID,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionConfigReference
        ),
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask: ...


class StatementPhasePublisher(Protocol):
    """Publish the sole extraction phase used by pipeline continuation."""

    async def dispatch_statements(
        self,
        document_id: UUID,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionConfigReference
        ),
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask: ...


class RAGPhasePublisher(Protocol):
    """Publish and observe already-reserved RAG work."""

    async def dispatch_rag(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask: ...

    async def observe_enqueue_best_effort(
        self,
        dispatch: EnqueuedPipelineTask,
    ) -> None: ...
