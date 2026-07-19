"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import OcrProvider


def build_default_ocr_provider(settings: Settings) -> OcrProvider:
    """Build the single GLM-OCR provider selected by current application policy."""

    from app.ingestion.ocr_providers.glm import GlmOcrProvider

    return GlmOcrProvider(settings)
