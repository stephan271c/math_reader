from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.host_tools.contracts import HostToolJobResponse
from app.host_tools.spool import HostToolSpool
from app.ingestion.ocr_providers.mineru_host_runtime import HostMineruRawRunner
from app.ingestion.ocr_providers.mineru_runtime import MineruRuntimeError
import app.ingestion.ocr_providers.mineru_host_runtime as host_runtime_module


async def test_host_runner_admits_fixed_raw_results_and_cleans_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = Settings(
        _env_file=None,
        host_tool_execution_mode="agent",
        host_tool_base_url="http://agent.test:8765",
        host_tool_token="t" * 32,
        host_tool_spool_root=tmp_path / "jobs",
    )
    spool = HostToolSpool(settings.host_tool_spool_root)
    requests = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def run_mineru(self, request):
            requests.append(request)
            spool.publish_result(
                request.job_id,
                operation="mineru",
                members={
                    "source.md": b"# Admitted",
                    "source_content_list_v2.json": b"[]",
                },
            )
            return HostToolJobResponse(
                protocol_version=1,
                job_id=request.job_id,
                status="succeeded",
                code="job_succeeded",
                result_member="result/manifest.json",
            )

    monkeypatch.setattr(
        host_runtime_module,
        "build_host_tool_client",
        lambda _settings: FakeClient(),
    )
    original_cleanup = HostToolSpool.cleanup_job

    def cleanup_then_fail(self, job_id):
        original_cleanup(self, job_id)
        raise PermissionError("synthetic cleanup failure")

    monkeypatch.setattr(HostToolSpool, "cleanup_job", cleanup_then_fail)

    result = await HostMineruRawRunner(settings=settings).run_pdf(b"%PDF-test")

    assert result.markdown == "# Admitted"
    assert result.content_list == []
    assert len(requests) == 1
    assert requests[0].method == "auto"
    assert list(settings.host_tool_spool_root.iterdir()) == []


async def test_host_runner_normalizes_spool_publication_os_error(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        host_tool_execution_mode="agent",
        host_tool_base_url="http://agent.test:8765",
        host_tool_token="t" * 32,
        host_tool_spool_root=tmp_path / "jobs",
    )
    runner = HostMineruRawRunner(settings=settings)

    class FailingSpool:
        def publish_mineru_input(self, _source_pdf):
            raise PermissionError("synthetic publication failure")

    runner._spool = FailingSpool()

    with pytest.raises(MineruRuntimeError, match="could not be published"):
        await runner.run_pdf(b"pdf")
