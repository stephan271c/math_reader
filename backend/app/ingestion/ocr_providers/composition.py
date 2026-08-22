"""Current application-wide OCR provider composition."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import (
    OcrProvider,
)
from app.ingestion.ocr_providers.mineru_runtime import MineruProcessState
from app.settings.application_preferences import get_process_boot_ocr_preference


def build_boot_ocr_provider(
    settings: Settings,
    *,
    mineru_process_state: MineruProcessState,
) -> OcrProvider:
    """Build the provider selected by the immutable process boot preference."""

    selected = get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider
        from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeManager

        return GlmOcrProvider(
            settings,
            runtime_manager=GlmOcrRuntimeManager(settings),
        )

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
    )

    readiness = mineru_process_state.readiness()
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
