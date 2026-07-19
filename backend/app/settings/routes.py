"""HTTP endpoints for backend-owned OCR settings."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request

from app.settings.ocr import (
    OcrPreference,
    OcrSettingsService,
    OcrSettingsStatus,
)


router = APIRouter(prefix="/settings")


def get_ocr_settings_service(request: Request) -> OcrSettingsService:
    """Return the process-scoped service initialized by FastAPI lifespan."""

    return cast(OcrSettingsService, request.app.state.ocr_settings_service)


OcrSettingsServiceDependency = Annotated[
    OcrSettingsService,
    Depends(get_ocr_settings_service),
]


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
