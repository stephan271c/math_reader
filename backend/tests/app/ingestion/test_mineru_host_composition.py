from __future__ import annotations

import pytest

from app.core.config import Settings
from app.host_tools.client import AvailableHostToolSnapshot
from app.host_tools.contracts import HostToolCapabilities
from app.host_tools.runtime import HostToolProcessState, UnavailableHostToolRuntime
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.contracts import OcrProviderUnavailableError
from app.ingestion.ocr_providers.mineru import MineruProvider
from app.ingestion.ocr_providers.mineru_runtime import MineruProcessState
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
            "protocol_version": 1,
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
                for name in ("pdflatex", "lualatex", "synctex")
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


async def test_agent_composition_uses_captured_mineru_capability(
    tmp_path,
    monkeypatch,
) -> None:
    state = HostToolProcessState()
    snapshot = AvailableHostToolSnapshot(_capabilities(mineru=True))
    state.capture(snapshot)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(
            MineruOcrPreference(provider="mineru", mineru_path=None)
        ),
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        first = build_boot_ocr_provider(
            _settings(tmp_path),
            mineru_process_state=MineruProcessState(),
            host_tool_process_state=state,
        )
        second = build_boot_ocr_provider(
            _settings(tmp_path),
            mineru_process_state=MineruProcessState(),
            host_tool_process_state=state,
        )
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(first, MineruProvider)
    assert isinstance(second, MineruProvider)
    assert state.runtime() is snapshot


@pytest.mark.parametrize(
    ("runtime", "message"),
    [
        (UnavailableHostToolRuntime("unreachable"), "Host-tool agent is unreachable"),
        (
            AvailableHostToolSnapshot(_capabilities(mineru=False)),
            "diagnostic=path_not_found; source=path",
        ),
    ],
)
async def test_agent_composition_preserves_unavailable_provider_contract(
    tmp_path,
    monkeypatch,
    runtime,
    message,
) -> None:
    state = HostToolProcessState()
    state.capture(runtime)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(
            MineruOcrPreference(provider="mineru", mineru_path=None)
        ),
    )
    get_process_boot_ocr_preference.cache_clear()
    try:
        provider = build_boot_ocr_provider(
            _settings(tmp_path),
            mineru_process_state=MineruProcessState(),
            host_tool_process_state=state,
        )
    finally:
        get_process_boot_ocr_preference.cache_clear()

    with pytest.raises(OcrProviderUnavailableError, match=message):
        await provider.ensure_ready()
