from __future__ import annotations

import pytest

from app.core.config import Settings
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.mineru import MineruProvider
from app.ingestion.ocr_providers.mineru_runtime import MineruRuntimeError
from app.settings.application_preferences import (
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    get_process_boot_ocr_preference,
    serialize_ocr_boot_preference,
)


async def test_composition_defers_missing_executable_failure_to_job(
    tmp_path, monkeypatch
):
    preference = MineruOcrPreference(
        provider="mineru", mineru_path=str(tmp_path / "missing")
    )
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV, serialize_ocr_boot_preference(preference)
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
        assert isinstance(provider, MineruProvider)
        await provider.ensure_ready()
        with pytest.raises(
            MineruRuntimeError, match="Configured MinerU path does not exist"
        ):
            MineruProvider.normalize(await provider.parse_pdf(b"pdf"))
    finally:
        get_process_boot_ocr_preference.cache_clear()
