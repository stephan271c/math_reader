"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import (
    OcrProvider,
)
from app.settings.ocr import get_process_boot_ocr_preference


def build_boot_ocr_provider(settings: Settings) -> OcrProvider:
    """Build the provider selected by the immutable process boot preference."""

    selected = get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider

        return GlmOcrProvider(settings)

    from app.ingestion.ocr_providers.mineru import (
        MineruProvider,
        UnavailableMineruProvider,
    )
    from app.ingestion.ocr_providers.mineru_runtime import (
        AvailableMineruRuntime,
        MineruExecutionContext,
        MineruInvocationSettings,
        MineruRawRunner,
        UnavailableMineruRuntime,
        get_process_mineru_readiness,
    )

    readiness = get_process_mineru_readiness()
    if readiness is None:
        raise RuntimeError("MinerU boot preference has no captured MinerU runtime.")
    if isinstance(readiness, AvailableMineruRuntime):
        context = MineruExecutionContext(
            runtime=readiness,
            invocation=MineruInvocationSettings(),
        )
        return MineruProvider(MineruRawRunner(context, settings=settings))
    if isinstance(readiness, UnavailableMineruRuntime):
        return UnavailableMineruProvider(readiness)
    raise AssertionError("Captured MinerU runtime has an unsupported state.")
