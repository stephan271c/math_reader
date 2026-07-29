"""Production composition for document ingestion and pipeline publication."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.document_pipeline.tasks import build_celery_document_pipeline_publisher
from app.ingestion.extraction_config_dispatcher import (
    ExtractionConfigHandoffDispatcher,
)
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.ownership import RAGLeasePolicy


def build_extraction_handoff_dispatcher(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
) -> ExtractionConfigHandoffDispatcher:
    """Build extraction handoff publication from application-owned state."""

    return ExtractionConfigHandoffDispatcher(
        session_factory,
        settings=settings,
        publisher=build_celery_document_pipeline_publisher(session_factory, settings),
    )


def build_admitted_rag_phase_dispatcher(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    settings: Settings,
) -> DurableAdmittedRAGPhaseDispatcher:
    """Build durable admitted-RAG publication from application-owned state."""

    return DurableAdmittedRAGPhaseDispatcher(
        session_factory,
        lease_policy=RAGLeasePolicy.from_settings(settings),
        publisher=build_celery_document_pipeline_publisher(session_factory, settings),
    )
