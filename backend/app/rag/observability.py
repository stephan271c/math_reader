"""Observability wiring for the RAG document pipeline phase."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    StageRecorderConfig,
)


RAG_STAGE_RECORDER = StageRecorderConfig(
    # RAG events share a phase and prefix so dashboards can group chunking,
    # embedding, and vector-write stages for the same document.
    pipeline_phase="rag",
    event_type_prefix="document_pipeline.rag",
    stage_log_extra_key="rag_stage",
    include_duration_and_error_in_payload=True,
)


def rag_stage_recorder(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    correlation: CorrelationSnapshot | None = None,
    logger: logging.Logger,
    logger_name: str,
) -> PipelineStageRecorder:
    """Create a recorder scoped to one document's RAG indexing run."""

    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
        correlation=correlation
        or CorrelationSnapshot(
            document_id=document_id,
            pipeline_phase=RAG_STAGE_RECORDER.pipeline_phase,
        ),
        logger=logger,
        logger_name=logger_name,
        config=RAG_STAGE_RECORDER,
    )
