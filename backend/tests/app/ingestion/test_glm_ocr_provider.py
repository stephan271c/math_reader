from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import app.ingestion.ocr_providers.glm as glm_module
from app.core.config import Settings
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.ingestion.ocr_providers.contracts import OcrRawResult
from app.ingestion.ocr_providers.glm_runtime import GlmOcrRuntimeManager
from app.settings.application_preferences import (
    GlmOcrPreference,
    get_process_boot_ocr_preference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    ApplicationPreferencesRepository,
    serialize_ocr_boot_preference,
)
from tests.ocr_fixtures import canonical_ocr_payload


class _ParseResponse:
    def __init__(self, *, markdown_result: str, json_result: object) -> None:
        self.markdown_result = markdown_result
        self.json_result = json_result


def _glm_provider(settings: Settings) -> GlmOcrProvider:
    return GlmOcrProvider(
        settings,
        runtime_manager=GlmOcrRuntimeManager(settings),
    )


async def test_glm_provider_preserves_invocation_and_canonical_output(
    monkeypatch,
) -> None:
    constructor_kwargs: dict[str, object] = {}
    parsed_path: Path | None = None
    external_parse_calls: list[object] = []
    real_external_parse = glm_module.parse_external_ocr_blocks_payload

    def counting_external_parse(payload: object, **kwargs: object):
        external_parse_calls.append(payload)
        return real_external_parse(payload, **kwargs)

    monkeypatch.setattr(
        glm_module,
        "parse_external_ocr_blocks_payload",
        counting_external_parse,
    )

    class _Parser:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback) -> None:
            return None

        def parse(self, path: str, *, save_layout_visualization: bool):
            nonlocal parsed_path
            parsed_path = Path(path)
            assert parsed_path.read_bytes() == b"%PDF-1.4 fake"
            assert save_layout_visualization is False
            return _ParseResponse(
                markdown_result=r"# Parsed $\mathbb { C }$" + "\x00 OCR",
                json_result=canonical_ocr_payload(
                    r"Parsed $\mathbb { C }$" + "\x00 OCR",
                    index=7,
                ),
            )

    def build_parser(**kwargs: object) -> _Parser:
        constructor_kwargs.update(kwargs)
        return _Parser()

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm._build_glm_ocr_parser",
        build_parser,
    )
    settings = Settings(
        _env_file=None,
        ocr_api_host="ocr.internal",
        ocr_api_port=9012,
        ocr_startup_timeout_seconds=600,
        ocr_layout_device="cpu",
        ocr_enable_layout=False,
    )

    provider = _glm_provider(settings)
    raw = await provider.parse_pdf(b"%PDF-1.4 fake")
    assert raw.markdown == r"# Parsed $\mathbb { C }$" + "\x00 OCR"
    assert raw.blocks == canonical_ocr_payload(
        r"Parsed $\mathbb { C }$" + "\x00 OCR", index=7
    )
    result = GlmOcrProvider.normalize(raw)

    assert constructor_kwargs == {
        "mode": "selfhosted",
        "model": "glm-ocr",
        "ocr_api_host": "ocr.internal",
        "ocr_api_port": 9012,
        "connect_timeout_seconds": 600,
        "layout_device": "cpu",
        "enable_layout": False,
    }
    assert parsed_path is not None
    assert not parsed_path.exists()
    assert result.content.markdown == r"# Parsed $\mathbb{C}$ OCR"
    assert result.content.copy_blocks() == canonical_ocr_payload(
        r"Parsed $\mathbb{C}$ OCR",
        index=7,
    )
    assert len(external_parse_calls) == 1


def test_glm_conversion_keeps_valid_neighbors_and_ignores_extra_metadata(
    caplog,
) -> None:
    before = canonical_ocr_payload("before")[0][0]
    before["future_metadata"] = {"confidence": 0.9}
    after = canonical_ocr_payload("after", index=2)[0][0]
    raw = OcrRawResult(
        markdown="before\nprivate text\nafter",
        blocks=[
            [
                before,
                {"content": "private text"},
                after,
            ]
        ],
    )
    result = GlmOcrProvider.normalize(raw)
    assert result.content.markdown == raw.markdown
    assert [b["content"] for b in result.content.copy_blocks()[0]] == [
        "before",
        "after",
    ]
    assert "future_metadata" not in result.content.copy_blocks()[0][0]
    assert "future_metadata" in raw.blocks[0][0]
    assert "source_block=1" in caplog.text
    assert "private text" not in caplog.text


def test_glm_parser_maps_startup_budget_to_sdk_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_kwargs: dict[str, Any] = {}
    parser = object()

    def build_glm_ocr(**kwargs: Any) -> object:
        constructor_kwargs.update(kwargs)
        return parser

    monkeypatch.setattr("glmocr.GlmOcr", build_glm_ocr)

    result = glm_module._build_glm_ocr_parser(
        mode="selfhosted",
        model="glm-ocr",
        ocr_api_host="ocr",
        ocr_api_port=8080,
        connect_timeout_seconds=600,
        layout_device="cpu",
        enable_layout=True,
    )

    assert result is parser
    assert constructor_kwargs["_dotted"] == {
        "pipeline.ocr_api.connect_timeout": 600,
    }


@pytest.mark.parametrize(
    ("raw_blocks", "message"),
    [
        ({"pages": []}, "OCR payload must be a list of pages"),
        ([[{"content": "missing fields"}]], "missing keys"),
    ],
)
async def test_glm_provider_retains_markdown_with_malformed_raw_blocks(
    monkeypatch,
    raw_blocks: object,
    message: str,
) -> None:
    class _Parser:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback) -> None:
            return None

        def parse(self, path: str, *, save_layout_visualization: bool):
            del path, save_layout_visualization
            return _ParseResponse(
                markdown_result="# Parsed OCR",
                json_result=raw_blocks,
            )

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm._build_glm_ocr_parser",
        lambda **kwargs: _Parser(),
    )

    settings = Settings(_env_file=None)
    result = GlmOcrProvider.normalize(await _glm_provider(settings).parse_pdf(b"pdf"))
    assert result.content.markdown == "# Parsed OCR"
    assert result.content.block_count == 0


def test_boot_ocr_composition_selects_glm() -> None:
    provider = build_boot_ocr_provider(
        Settings(_env_file=None),
    )

    assert isinstance(provider, GlmOcrProvider)


def test_worker_snapshot_remains_active_across_configured_file_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = ApplicationPreferencesRepository(tmp_path / "config.json")
    repository.write_ocr(GlmOcrPreference(provider="glmocr"))
    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(repository.path))
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(GlmOcrPreference(provider="glmocr")),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        first = build_boot_ocr_provider(
            Settings(_env_file=None),
        )
        repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))
        second = build_boot_ocr_provider(
            Settings(_env_file=None),
        )
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(first, GlmOcrProvider)
    assert isinstance(second, GlmOcrProvider)
