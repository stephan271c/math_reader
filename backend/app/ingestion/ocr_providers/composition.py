"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import (
    OcrProvider,
    OcrProviderUnavailableError,
)
from app.settings.ocr import get_process_boot_ocr_preference


def build_boot_ocr_provider(settings: Settings) -> OcrProvider:
    """Build the provider selected by the immutable process boot preference."""

    selected = get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider

        return GlmOcrProvider(settings)

    from app.ingestion.ocr_providers.mineru import MineruProvider
    from app.ingestion.ocr_providers.mineru_runtime import (
        MineruRawRunner,
        get_process_mineru_readiness,
    )

    try:
        readiness = get_process_mineru_readiness()
    except RuntimeError as exc:
        raise OcrProviderUnavailableError(
            "MinerU OCR execution is unavailable because readiness was not "
            "captured at process boot."
        ) from exc
    if readiness is None:
        raise OcrProviderUnavailableError(
            "MinerU OCR execution is unavailable because the boot preference "
            "did not capture a MinerU runtime."
        )
    runner = (
        MineruRawRunner(readiness, settings=settings) if readiness.available else None
    )
    return MineruProvider(readiness, runner=runner)
