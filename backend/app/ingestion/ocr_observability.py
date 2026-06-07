from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    StageRecorderConfig,
)


OCR_STAGE_RECORDER = StageRecorderConfig(
    pipeline_phase="ocr",
    event_type_prefix="document_pipeline.ocr",
    stage_log_extra_key="ocr_stage",
    db_failure_message="Failed to record OCR observability event.",
)


def ocr_stage_recorder(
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
        config=OCR_STAGE_RECORDER,
    )
