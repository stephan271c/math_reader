from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    StageRecorderConfig,
)


RAG_STAGE_RECORDER = StageRecorderConfig(
    pipeline_phase="rag",
    event_type_prefix="document_pipeline.rag",
    stage_log_extra_key="rag_stage",
    db_failure_message="Failed to record RAG observability event.",
    include_duration_and_error_in_payload=True,
)


def rag_stage_recorder(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    logger: logging.Logger,
    logger_name: str,
) -> PipelineStageRecorder:
    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
        logger=logger,
        logger_name=logger_name,
        config=RAG_STAGE_RECORDER,
    )
