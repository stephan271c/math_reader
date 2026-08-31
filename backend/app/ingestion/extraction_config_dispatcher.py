"""Prepare compact extraction references and publish pipeline tasks."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.document_pipeline.gateway import ExtractionPhasePublisher
from app.document_pipeline.publication import EnqueuedPipelineTask
from app.document_pipeline.state import DocumentPipelineStateService
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    reference_from_admitted_config,
    require_statement_extraction_protocol,
)
from app.ingestion.schemas import AdmittedExtractionPipelineConfig


class ExtractionConfigHandoffDispatcher:
    """Fence dispatch and queue only a symbolic provider/model identity."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
        publisher: ExtractionPhasePublisher,
    ) -> None:
        del settings
        self.session_factory = session_factory
        self.publisher = publisher

    async def dispatch_ocr(
        self,
        document_id: UUID,
        *,
        extraction_config: AdmittedExtractionPipelineConfig | None,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
            expected_generation_id=expected_generation_id,
        )
        return await self.publisher.dispatch_ocr(
            document_id,
            reference,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
        )

    async def dispatch_statements(
        self,
        document_id: UUID,
        *,
        extraction_config: AdmittedExtractionPipelineConfig,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        reference = await self.prepare_reference(
            document_id,
            extraction_config=extraction_config,
            expected_generation_id=expected_generation_id,
        )
        if reference is None:
            raise ValueError("Statement extraction requires extraction settings.")
        return await self.publisher.dispatch_statements(
            document_id,
            reference,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
        )

    async def dispatch_statement_reference(
        self,
        document_id: UUID,
        *,
        extraction_config_reference: ExtractionConfigReference,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        """Republish an already admitted symbolic reference unchanged."""

        await self.prepare_reference(
            document_id,
            extraction_config=None,
            expected_generation_id=expected_generation_id,
        )
        require_statement_extraction_protocol(extraction_config_reference.api_protocol)
        return await self.publisher.dispatch_statements(
            document_id,
            extraction_config_reference,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
        )

    async def prepare_reference(
        self,
        document_id: UUID,
        *,
        extraction_config: AdmittedExtractionPipelineConfig | None,
        expected_generation_id: UUID,
    ) -> ExtractionConfigReference | None:
        async with self.session_factory() as session:
            await DocumentPipelineStateService(session).require_current_generation(
                document_id=document_id,
                expected_generation_id=expected_generation_id,
            )
        if extraction_config is None:
            return None
        return reference_from_admitted_config(extraction_config)
