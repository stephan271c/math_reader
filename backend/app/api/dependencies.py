"""FastAPI dependency providers shared by API route modules."""

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.composition import (
    build_admitted_rag_phase_dispatcher,
    build_extraction_handoff_dispatcher,
)
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.composition import build_celery_document_pipeline_publisher


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield one request-scoped database session from the configured factory."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


def get_metadata_phase_publisher(request: Request) -> CeleryDocumentPipelinePublisher:
    """Compose the independent metadata publication boundary."""
    return build_celery_document_pipeline_publisher(
        request.app.state.session_factory,
        request.app.state.settings,
    )


def get_extraction_handoff_dispatcher(
    request: Request,
) -> ExtractionConfigHandoffDispatcher:
    """Compose extraction handoff publication from application dependencies."""

    return build_extraction_handoff_dispatcher(
        request.app.state.session_factory,
        settings=request.app.state.settings,
    )


def get_admitted_rag_phase_dispatcher(
    request: Request,
) -> DurableAdmittedRAGPhaseDispatcher:
    """Compose durable RAG publication from application dependencies."""

    return build_admitted_rag_phase_dispatcher(
        request.app.state.session_factory,
        settings=request.app.state.settings,
    )
