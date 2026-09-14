"""HTTP endpoints for backend-owned application settings."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import Settings
from app.external_sources.models import ExternalSourcePreferenceSource
from app.external_sources.background_sync import LOCAL_SYNC_SOURCES
from app.external_sources.scheduler import ExternalSourceScheduler
from app.settings.external_sources import (
    ExternalSourceSettingResponse,
    ExternalSourceSettingUpdate,
    ExternalSourceSettingsService,
)
from app.settings.application_preferences import (
    OcrPreference,
    OcrSettingsService,
    OcrSettingsStatus,
    VectorEmbeddingPreference,
    VectorEmbeddingSettingsService,
    VectorEmbeddingSettingsStatus,
)


router = APIRouter(prefix="/settings")

SessionDependency = Annotated[AsyncSession, Depends(get_session)]


def get_ocr_settings_service(request: Request) -> OcrSettingsService:
    """Return the process-scoped service initialized by FastAPI lifespan."""

    return cast(OcrSettingsService, request.app.state.ocr_settings_service)


OcrSettingsServiceDependency = Annotated[
    OcrSettingsService,
    Depends(get_ocr_settings_service),
]


def get_vector_embedding_settings_service(
    request: Request,
) -> VectorEmbeddingSettingsService:
    """Return the process-scoped embedding settings service."""

    return cast(
        VectorEmbeddingSettingsService,
        request.app.state.vector_embedding_settings_service,
    )


VectorEmbeddingSettingsServiceDependency = Annotated[
    VectorEmbeddingSettingsService,
    Depends(get_vector_embedding_settings_service),
]


class ExtractionSettingsRead(BaseModel):
    chunk_limit: int = Field(ge=1)
    concurrency: int = Field(ge=1)


@router.get(
    "/extraction",
    response_model=ExtractionSettingsRead,
    operation_id="getExtractionSettings",
)
def get_extraction_settings(request: Request) -> ExtractionSettingsRead:
    settings = cast(Settings, request.app.state.settings)
    return ExtractionSettingsRead(
        chunk_limit=settings.app_extraction_chunk_max_chars,
        concurrency=settings.app_extraction_concurrency,
    )


@router.get(
    "/ocr",
    response_model=OcrSettingsStatus,
    operation_id="getOcrSettings",
)
def get_ocr_settings(
    service: OcrSettingsServiceDependency,
) -> OcrSettingsStatus:
    return service.status()


@router.put(
    "/ocr",
    response_model=OcrSettingsStatus,
    operation_id="updateOcrSettings",
)
def update_ocr_settings(
    preference: OcrPreference,
    service: OcrSettingsServiceDependency,
) -> OcrSettingsStatus:
    return service.update(preference)


@router.get(
    "/vector-embeddings",
    response_model=VectorEmbeddingSettingsStatus,
    operation_id="getVectorEmbeddingSettings",
)
def get_vector_embedding_settings(
    service: VectorEmbeddingSettingsServiceDependency,
) -> VectorEmbeddingSettingsStatus:
    return service.status()


@router.put(
    "/vector-embeddings",
    response_model=VectorEmbeddingSettingsStatus,
    operation_id="updateVectorEmbeddingSettings",
)
def update_vector_embedding_settings(
    preference: VectorEmbeddingPreference,
    service: VectorEmbeddingSettingsServiceDependency,
) -> VectorEmbeddingSettingsStatus:
    return service.update(preference)


@router.get(
    "/external-sources",
    response_model=list[ExternalSourceSettingResponse],
    operation_id="listExternalSourceSettings",
)
async def list_external_source_settings(
    session: SessionDependency,
) -> tuple[ExternalSourceSettingResponse, ...]:
    settings = await ExternalSourceSettingsService(session).list()
    return tuple(ExternalSourceSettingResponse.model_validate(row) for row in settings)


@router.put(
    "/external-sources/{source}",
    response_model=ExternalSourceSettingResponse,
    operation_id="updateExternalSourceSetting",
)
async def update_external_source_setting(
    source: ExternalSourcePreferenceSource,
    update: ExternalSourceSettingUpdate,
    session: SessionDependency,
    request: Request,
) -> ExternalSourceSettingResponse:
    setting = await ExternalSourceSettingsService(session).update(
        source,
        enabled=update.enabled,
    )
    if update.enabled and source in LOCAL_SYNC_SOURCES:
        scheduler = cast(
            ExternalSourceScheduler, request.app.state.external_source_scheduler
        )
        scheduler.wake()
    return ExternalSourceSettingResponse.model_validate(setting)
