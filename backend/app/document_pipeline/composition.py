"""Producer-only composition for document task publication."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.task_queue import get_task_queue_app


def build_celery_document_pipeline_publisher(
    session_factory: async_sessionmaker[AsyncSession],
    publisher_settings: Settings,
) -> CeleryDocumentPipelinePublisher:
    return CeleryDocumentPipelinePublisher(
        session_factory,
        publisher_settings,
        celery_app=get_task_queue_app(publisher_settings),
    )
