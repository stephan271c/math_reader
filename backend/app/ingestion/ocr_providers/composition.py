"""Compose OCR execution from the process's configured provider."""

from __future__ import annotations

from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import OcrProvider
from app.settings.application_preferences import get_process_boot_ocr_preference


def build_boot_ocr_provider(settings: Settings) -> OcrProvider:
    """Keep provider choice fixed; discover and execute MinerU on every job."""
    selected = get_process_boot_ocr_preference()
    if selected.provider == "glmocr":
        from app.ingestion.ocr_providers.glm import GlmOcrProvider
        from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeManager

        return GlmOcrProvider(settings, runtime_manager=GlmOcrRuntimeManager(settings))

    from app.ingestion.ocr_providers.mineru import MineruProvider

    if settings.host_tool_execution_mode == "agent":
        from app.ingestion.ocr_providers.mineru_host_runtime import HostMineruRawRunner

        return MineruProvider(HostMineruRawRunner(settings=settings))

    from app.ingestion.ocr_providers.mineru_runtime import (
        MineruExecutionContext,
        MineruRawRunner,
    )

    return MineruProvider(
        MineruRawRunner(MineruExecutionContext(preference=selected), settings=settings)
    )
