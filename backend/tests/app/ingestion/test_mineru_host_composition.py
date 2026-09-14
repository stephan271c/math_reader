from __future__ import annotations

from app.ingestion.ocr_providers.mineru import MineruProvider

import pytest

from app.core.config import Settings
from app.host_tools.client import AvailableHostToolSnapshot
from app.host_tools.contracts import HostToolCapabilities
from app.host_tools.runtime import HostToolProcessState, UnavailableHostToolRuntime
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.settings.application_preferences import (
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    get_process_boot_ocr_preference,
    serialize_ocr_boot_preference,
)


def _capabilities(*, mineru: bool) -> HostToolCapabilities:
    executable = "/usr/local/bin/mineru" if mineru else None
    return HostToolCapabilities.model_validate(
        {
            "protocol_version": 2,
            "status": "ok",
            "mineru": {
                "available": mineru,
                "version": "3.4.0" if mineru else None,
                "configured_path": None,
                "executable": executable,
                "discovery_source": "path",
                "attempts": (
                    [{"candidate": executable, "diagnostic": "available"}]
                    if executable is not None
                    else []
                ),
                "diagnostic": None if mineru else "path_not_found",
            },
            "tex": {
                name: {"available": False, "version": None}
                for name in ("pdflatex", "lualatex", "xelatex", "latex", "synctex")
            },
        }
    )


def _settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        host_tool_execution_mode="agent",
        host_tool_base_url="http://agent.test:8765",
        host_tool_token="t" * 32,
        host_tool_spool_root=tmp_path / "jobs",
    )


@pytest.mark.parametrize(
    "cached_runtime",
    [
        UnavailableHostToolRuntime("unreachable"),
        AvailableHostToolSnapshot(_capabilities(mineru=False)),
    ],
)
async def test_agent_ocr_executes_despite_unavailable_boot_snapshot(
    tmp_path, monkeypatch, cached_runtime
):
    import app.celery_app as celery_module
    from app.ingestion.ocr_providers.mineru_host_runtime import HostMineruRawRunner
    from app.ingestion.ocr_providers.mineru_runtime import MineruRawOutput

    state = HostToolProcessState()
    state.capture(cached_runtime)
    monkeypatch.setattr(celery_module, "host_tool_process_state", state)
    calls = []

    async def run_pdf(self, source_pdf):
        calls.append(source_pdf)
        return MineruRawOutput(
            markdown="# Parsed",
            content_list=[
                [
                    {
                        "type": "paragraph",
                        "content": {
                            "paragraph_content": [{"type": "text", "content": "Parsed"}]
                        },
                        "bbox": [10, 20, 300, 60],
                    }
                ]
            ],
        )

    monkeypatch.setattr(HostMineruRawRunner, "run_pdf", run_pdf)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(
            MineruOcrPreference(provider="mineru", mineru_path=None)
        ),
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        provider = build_boot_ocr_provider(_settings(tmp_path))
        await provider.ensure_ready()
        result = MineruProvider.normalize(await provider.parse_pdf(b"%PDF retry"))
    finally:
        get_process_boot_ocr_preference.cache_clear()
    assert calls == [b"%PDF retry"]
    assert result.content.markdown == "# Parsed"
