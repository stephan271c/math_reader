"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import OcrProvider
from app.settings.ocr import OcrPreference, get_process_boot_ocr_preference


class OcrProviderUnavailableError(RuntimeError):
    """The selected boot provider has no executable adapter in this build."""


def build_default_ocr_provider(
    settings: Settings,
    preference: OcrPreference | None = None,
) -> OcrProvider:
    """Build the provider selected by the immutable process boot preference."""

    selected = preference or get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider

        return GlmOcrProvider(settings)
    raise OcrProviderUnavailableError(
        "MinerU OCR execution is not available until its host adapter is installed. "
        "Update OCR settings and restart Math Reader to use GLM-OCR."
    )
