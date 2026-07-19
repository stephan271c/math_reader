"""OCR observability recorder configuration for app pipeline events."""

from __future__ import annotations

import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import OcrProviderIdentity
from app.observability.contracts import CorrelationSnapshot
from app.observability.stage_recorder import (
    PipelineStageRecorder,
    StageRecorderConfig,
)


OCR_STAGE_RECORDER = StageRecorderConfig(
    pipeline_phase="ocr",
    event_type_prefix="document_pipeline.ocr",
    stage_log_extra_key="ocr_stage",
)


def ocr_stage_recorder(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    document_id: UUID,
    provider_identity: OcrProviderIdentity,
    correlation: CorrelationSnapshot | None = None,
    logger: logging.Logger,
    logger_name: str,
) -> PipelineStageRecorder:
    """Build the app recorder for OCR stage events."""

    provider_fields = provider_identity.observability_fields()
    return PipelineStageRecorder(
        session_factory,
        settings,
        document_id=document_id,
        correlation=correlation
        or CorrelationSnapshot(
            document_id=document_id,
            pipeline_phase=OCR_STAGE_RECORDER.pipeline_phase,
        ),
        logger=logger,
        logger_name=logger_name,
        config=OCR_STAGE_RECORDER,
        static_log_extra=provider_fields,
        static_payload_json=provider_fields,
    )
