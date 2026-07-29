from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.ingestion.ocr_providers.mineru as mineru_module
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.core.config import Settings
from app.ingestion.ocr_providers.contracts import OcrProviderUnavailableError
from app.ingestion.ocr_providers.mineru import MineruProvider, UnavailableMineruProvider
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutionContext,
    MineruRawRunner,
    UnavailableMineruRuntime,
)
from tests.app.ingestion.mineru_provider_scenarios import (
    _block,
    _OwnedTemporaryDirectory,
    _spans,
    _text,
)
from tests.app.observability.logging_helpers import capture_app_logger


async def test_unavailable_provider_defers_stable_failure_to_readiness_boundary() -> (
    None
):
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )
    provider = UnavailableMineruProvider(readiness)

    assert provider.identity.observability_fields() == {"ocr_provider": "mineru"}
    assert provider.runtime_observability_payload(verify_generation=True) == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": True,
    }
    with pytest.raises(
        OcrProviderUnavailableError,
        match="MinerU executable was not found on PATH",
    ):
        await provider.ensure_ready()


async def test_runner_returns_data_before_temporary_outputs_are_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_root = tmp_path / "provider-owned-job"
    selected_paths: tuple[Path, Path] | None = None
    commands: list[tuple[str, ...]] = []
    real_normalize = mineru_module.normalize_mineru_output

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs):
        nonlocal selected_paths
        del kwargs
        commands.append(argv)
        output_root = Path(argv[argv.index("-o") + 1])
        nested = output_root / "source" / "hybrid_auto"
        nested.mkdir(parents=True)
        markdown_path = nested / "source.md"
        content_list_path = nested / "source_content_list_v2.json"
        markdown_path.write_text("line one", encoding="utf-8")
        content_list_path.write_text(
            json.dumps(
                [
                    [
                        _block(
                            "paragraph",
                            _spans("paragraph_content", _text("line one")),
                        )
                    ]
                ]
            ),
            encoding="utf-8",
        )
        selected_paths = (markdown_path, content_list_path)
        return runtime_module._CommandResult(0, "")

    def checked_normalize(**kwargs):
        assert selected_paths is not None
        assert not job_root.exists()
        assert all(not path.exists() for path in selected_paths)
        return real_normalize(**kwargs)

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    monkeypatch.setattr(mineru_module, "normalize_mineru_output", checked_normalize)
    readiness = AvailableMineruRuntime(
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
    )

    context = MineruExecutionContext(runtime=readiness)
    runner = MineruRawRunner(context, settings=Settings(_env_file=None))
    provider = MineruProvider(runner)

    with capture_app_logger(caplog, 20, runtime_module.__name__):
        result = await provider.parse_pdf(b"pdf")

    assert result.content.markdown == "line one"
    assert provider.identity.version == context.runtime.version
    assert provider.runtime_observability_payload(verify_generation=True) == {
        **context.invocation.observability_fields(),
        "verify_generation": True,
    }
    assert result.provider_metadata.observability_fields() == {
        **context.invocation.observability_fields(),
        "ocr_content_list_version": "v2",
    }
    assert commands[0][0] == context.runtime.executable
    assert commands[0][commands[0].index("-m") + 1] == context.invocation.method
    assert commands[0][commands[0].index("-b") + 1] == context.invocation.backend
    assert commands[0][commands[0].index("--effort") + 1] == context.invocation.effort
    execution_records = [
        record
        for record in caplog.records
        if record.name == runtime_module.__name__
        and record.message.startswith("MinerU execution")
    ]
    assert len(execution_records) == 2
    assert all(
        record.ocr_provider_version == context.runtime.version
        and record.ocr_method == context.invocation.method
        and record.ocr_backend == context.invocation.backend
        and record.ocr_effort == context.invocation.effort
        for record in execution_records
    )
    assert selected_paths is not None
    assert not job_root.exists()
    assert all(not path.exists() for path in selected_paths)
