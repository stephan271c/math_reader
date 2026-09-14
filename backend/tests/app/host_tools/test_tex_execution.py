from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.host_tools.client import AvailableHostToolSnapshot
from app.host_tools.contracts import HostToolCapabilities, HostToolJobResponse
from app.host_tools.spool import (
    HostToolSpoolError,
    PublishedHostToolJob,
    TexSpoolArtifact,
    TexSpoolResult,
)
from app.host_tools.tex_execution import HostTexExecutionBackend, _publish_artifacts
import app.host_tools.tex_execution as tex_execution_module


def _capabilities() -> AvailableHostToolSnapshot:
    return AvailableHostToolSnapshot(
        HostToolCapabilities.model_validate(
            {
                "protocol_version": 2,
                "status": "ok",
                "mineru": {
                    "available": False,
                    "version": None,
                    "configured_path": None,
                    "executable": None,
                    "discovery_source": "path",
                    "attempts": [],
                    "diagnostic": "path_not_found",
                },
                "tex": {
                    "pdflatex": {"available": True, "version": "pdftex 1"},
                    "lualatex": {"available": False, "version": None},
                    "synctex": {"available": True, "version": "synctex 1"},
                    "xelatex": {"available": False, "version": None},
                    "latex": {"available": False, "version": None},
                },
            }
        )
    )


def test_aux_execution_uses_typed_request_and_imports_raw_artifacts(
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
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "main.tex").write_text("source", encoding="utf-8")
    job_id = "a" * 32
    host_root = f"/host/jobs/.work-{job_id}-random123/source"
    requests = []
    cleaned = []

    class FakeSpool:
        def publish_tex_input(self, members):
            assert members == {"main.tex": b"source"}
            return PublishedHostToolJob(job_id=job_id, operation="tex")

        def read_tex_result(self, requested_job_id, **kwargs):
            assert requested_job_id == job_id
            assert kwargs == {
                "phase": "aux",
                "target_member": "main.tex",
                "expected_query_ids": (),
            }
            return TexSpoolResult(
                phase="aux",
                target_member="main.tex",
                execution_source_root=host_root,
                artifacts=(
                    TexSpoolArtifact("aux", "main.aux", b"aux"),
                    TexSpoolArtifact(
                        "fls",
                        "main.fls",
                        f"PWD {host_root}\nINPUT {host_root}/main.tex\n".encode(),
                    ),
                ),
                query_outputs={},
            )

        def cleanup_job(self, requested_job_id):
            cleaned.append(requested_job_id)
            raise PermissionError("synthetic cleanup failure")

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def run_tex(self, request, *, cancellation_event):
            assert cancellation_event is None
            requests.append(request)
            return HostToolJobResponse(
                protocol_version=2,
                job_id=request.job_id,
                status="succeeded",
                code="job_succeeded",
                result_member="result/manifest.json",
            )

    backend = HostTexExecutionBackend(
        settings=settings,
        capabilities=_capabilities(),
    )
    backend._spool = FakeSpool()
    monkeypatch.setattr(
        tex_execution_module,
        "build_host_tool_sync_client",
        lambda _settings: FakeClient(),
    )

    outcome = backend.run_aux(
        source_workspace=workspace,
        target_member="main.tex",
        engine="pdflatex",
        timeout_seconds=10,
        cancellation_event=None,
    )

    assert outcome.return_code == 0
    assert requests[0].phase == "aux"
    assert requests[0].queries == ()
    assert (workspace / "main.aux").read_bytes() == b"aux"
    assert str(workspace.resolve()) in (workspace / "main.fls").read_text()
    assert host_root not in (workspace / "main.fls").read_text()
    assert cleaned == [job_id]


def test_late_invalid_artifact_leaves_existing_workspace_unchanged(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "main.tex").write_text("source", encoding="utf-8")
    (workspace / "main.aux").write_bytes(b"original aux")
    result = TexSpoolResult(
        phase="aux",
        target_member="main.tex",
        execution_source_root="/host/.work-" + "a" * 32 + "-suffix/source",
        artifacts=(
            TexSpoolArtifact("aux", "main.aux", b"replacement aux"),
            TexSpoolArtifact("fls", "unexpected.fls", b"invalid recorder"),
        ),
        query_outputs={},
    )

    with pytest.raises(HostToolSpoolError, match="kind is inconsistent"):
        _publish_artifacts(result, source_workspace=workspace)

    assert (workspace / "main.aux").read_bytes() == b"original aux"
    assert not (workspace / "unexpected.fls").exists()
