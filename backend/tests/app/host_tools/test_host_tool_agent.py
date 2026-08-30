from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import host_tool_wire
from app.host_tools.contracts import MineruCapability


ROOT = Path(__file__).resolve().parents[4]
AGENT_PATH = ROOT / "scripts" / "host_tool_agent.py"
SCRIPTS_ROOT = ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from host_tool_agent import process as process_module  # noqa: E402
from host_tool_agent import spool as spool_module  # noqa: E402
from host_tool_agent import http as http_module  # noqa: E402
from host_tool_agent import tools as tools_module  # noqa: E402
from host_tool_agent.http import (  # noqa: E402
    HostToolServer,
)
from host_tool_agent.process import (  # noqa: E402
    ActiveJob,
    JobRegistry,
    ProcessOutcome,
    ProcessReapError,
    _run_process,
    _terminate_and_reap,
)
from host_tool_agent.spool import (  # noqa: E402
    RequestRejected,
    _collect_aux_artifacts,
    _load_compile_manifest,
    _materialize_mineru_input,
    _materialize_tex_input,
    _publish_result,
    _result_tree_budget,
)
from host_tool_agent.tools import (  # noqa: E402
    _run_mineru,
    _run_tex,
    load_configuration,
)
from host_tool_agent.types import (  # noqa: E402
    Configuration,
    ConfigurationError,
    MineruCapability as ProducedMineruCapability,
    ToolCapability,
)
from host_tool_wire import decode_tex_request as _parse_tex_request  # noqa: E402
from host_tool_wire import STALE_JOB_SECONDS  # noqa: E402

pytestmark = pytest.mark.loopback


def test_agent_imports_shared_wire_limits_and_paths() -> None:
    shared_facts = (
        (http_module, "PROTOCOL_VERSION", "PROTOCOL_VERSION"),
        (http_module, "AUTH_HEADER", "AUTH_HEADER"),
        (http_module, "HEALTH_PATH", "HEALTH_PATH"),
        (http_module, "CAPABILITIES_PATH", "CAPABILITIES_PATH"),
        (http_module, "MINERU_PATH", "MINERU_PATH"),
        (http_module, "TEX_PATH", "TEX_PATH"),
        (http_module, "MAX_REQUEST_BYTES", "MAX_HTTP_BYTES"),
        (spool_module, "FIXED_OPERATION", "FIXED_OPERATION"),
        (spool_module, "FIXED_MINERU_INPUT", "FIXED_MINERU_INPUT"),
        (spool_module, "FIXED_TEX_INPUT_ROOT", "FIXED_TEX_INPUT_ROOT"),
        (spool_module, "FIXED_RESULT_ROOT", "FIXED_RESULT_ROOT"),
        (spool_module, "FIXED_MANIFEST", "FIXED_MANIFEST"),
        (spool_module, "FIXED_TEX_ARTIFACT_ROOT", "FIXED_TEX_ARTIFACT_ROOT"),
        (spool_module, "MAX_TEX_AUX_BYTES", "MAX_TEX_AUX_BYTES"),
        (spool_module, "MAX_TEX_FLS_BYTES", "MAX_TEX_FLS_BYTES"),
        (spool_module, "MAX_TEX_PDF_BYTES", "MAX_TEX_PDF_BYTES"),
        (spool_module, "MAX_TEX_SYNCTEX_BYTES", "MAX_TEX_SYNCTEX_BYTES"),
        (spool_module, "MAX_TEX_MEMBER_BYTES", "MAX_TEX_MEMBER_BYTES"),
        (spool_module, "MAX_TEX_MEMBERS", "MAX_TEX_MEMBERS"),
        (spool_module, "MAX_TEX_TOTAL_BYTES", "MAX_TEX_TOTAL_BYTES"),
        (spool_module, "MAX_RESULT_BYTES", "MAX_RESULT_BYTES"),
        (spool_module, "MAX_RESULT_MEMBERS", "MAX_RESULT_MEMBERS"),
        (
            tools_module,
            "MAX_SYNCTEX_QUERY_OUTPUT_BYTES",
            "MAX_SYNCTEX_QUERY_OUTPUT_BYTES",
        ),
        (tools_module, "MAX_TEX_QUERIES", "MAX_TEX_QUERIES"),
        (tools_module, "FIXED_MANIFEST", "FIXED_MANIFEST"),
        (tools_module, "FIXED_RESULT_ROOT", "FIXED_RESULT_ROOT"),
        (tools_module, "FIXED_MINERU_MARKDOWN", "FIXED_MINERU_MARKDOWN"),
        (
            tools_module,
            "FIXED_MINERU_CONTENT_LIST",
            "FIXED_MINERU_CONTENT_LIST",
        ),
        (tools_module, "FIXED_TEX_ARTIFACT_ROOT", "FIXED_TEX_ARTIFACT_ROOT"),
        (tools_module, "FIXED_TEX_QUERY_ROOT", "FIXED_TEX_QUERY_ROOT"),
        (
            tools_module,
            "MINERU_BOOT_PROBE_BUDGET_SECONDS",
            "MINERU_BOOT_PROBE_BUDGET_SECONDS",
        ),
        (
            tools_module,
            "MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS",
            "MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS",
        ),
    )
    for module, local_name, wire_name in shared_facts:
        assert getattr(module, local_name) == getattr(host_tool_wire, wire_name)
    assert spool_module._JOB_ID_RE is host_tool_wire.JOB_ID_RE


def _executable(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _configuration(
    spool: Path,
    *,
    mineru: Path | None = None,
    pdflatex: Path | None = None,
    lualatex: Path | None = None,
    synctex: Path | None = None,
):
    spool.mkdir(mode=0o700)

    def capability(path: Path | None):
        return (
            ToolCapability(str(path), "1.2.3") if path else ToolCapability(None, None)
        )

    mineru_capability = (
        ProducedMineruCapability(
            configured_path=str(mineru),
            executable=str(mineru),
            version="1.2.3",
            discovery_source="configured",
            attempts=((str(mineru), "available"),),
            diagnostic=None,
        )
        if mineru
        else ProducedMineruCapability(
            configured_path=None,
            executable=None,
            version=None,
            discovery_source="path",
            attempts=(),
            diagnostic="path_not_found",
        )
    )

    return Configuration(
        "127.0.0.1",
        0,
        "t" * 32,
        spool,
        mineru_capability,
        capability(pdflatex),
        capability(lualatex),
        capability(synctex),
    )


def test_agent_capability_value_objects_have_fixed_coherent_shapes() -> None:
    assert ToolCapability(None, None).response() == {
        "available": False,
        "version": None,
    }
    with pytest.raises(ValueError, match="executable and version"):
        ToolCapability("/usr/bin/pdflatex", None)
    with pytest.raises(ValueError, match="terminal diagnostic"):
        ProducedMineruCapability(
            configured_path="/opt/mineru",
            executable=None,
            version=None,
            discovery_source="configured",
            attempts=(("/opt/mineru/bin/mineru", "probe_failed"),),
            diagnostic="version_unrecognized",
        )


@pytest.mark.parametrize(
    ("source", "configured_path", "diagnostic", "accepted"),
    [
        ("path", None, "path_not_found", True),
        ("path", None, "probe_budget_exhausted", True),
        ("path", None, "configured_path_missing", False),
        ("path", None, "no_supported_candidate", False),
        ("configured", "/opt/mineru", "configured_path_missing", True),
        ("configured", "/opt/mineru", "configured_path_unsupported", True),
        ("configured", "/opt/mineru", "probe_budget_exhausted", True),
        ("configured", "/opt/mineru", "path_not_found", False),
        ("configured", "/opt/mineru", "no_supported_candidate", False),
    ],
)
def test_agent_no_attempt_mineru_diagnostics_match_discovery_source(
    source: str,
    configured_path: str | None,
    diagnostic: str,
    accepted: bool,
) -> None:
    payload = {
        "configured_path": configured_path,
        "executable": None,
        "version": None,
        "discovery_source": source,
        "attempts": (),
        "diagnostic": diagnostic,
    }

    if accepted:
        assert ProducedMineruCapability(**payload).diagnostic == diagnostic
    else:
        with pytest.raises(ValueError, match="discovery source"):
            ProducedMineruCapability(**payload)


@pytest.fixture
def running_server(tmp_path: Path):
    mineru = _executable(
        tmp_path / "mineru",
        """#!/usr/bin/python3
import json
from pathlib import Path
import sys
args = sys.argv[1:]
source = Path(args[args.index('-p') + 1])
output = Path(args[args.index('-o') + 1]) / source.stem / 'hybrid_auto'
output.mkdir(parents=True)
(output / 'source.md').write_text('# admitted result', encoding='utf-8')
(output / 'source_content_list_v2.json').write_text(json.dumps([{'type': 'text'}]), encoding='utf-8')
""",
    )
    server = HostToolServer(_configuration(tmp_path / "spool", mineru=mineru))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _request(
    base_url: str,
    path: str,
    *,
    token: str = "t" * 32,
    payload: object | None = None,
) -> tuple[int, dict[str, object]]:
    data = None
    headers = {"Authorization": f"Bearer {token}"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    request = Request(base_url + path, data=data, headers=headers, method=method)
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())
    with response:
        return response.status, json.loads(response.read())


def _publish_mineru_job(spool: Path, job_id: str) -> Path:
    job = spool / job_id
    (job / "input").mkdir(parents=True)
    (job / "operation.json").write_text('{"operation":"mineru"}', encoding="ascii")
    (job / "input" / "source.pdf").write_bytes(b"%PDF-1.4\nsynthetic")
    return job


def _publish_tex_job(spool: Path, job_id: str) -> Path:
    job = spool / job_id
    source = job / "input" / "source"
    (source / "sections").mkdir(parents=True)
    (job / "operation.json").write_text('{"operation":"tex"}', encoding="ascii")
    (source / "main.tex").write_text("\\input{sections/body}", encoding="utf-8")
    (source / "sections" / "body.tex").write_text("body", encoding="utf-8")
    return job


def _publish_tex_query_job(spool: Path, job_id: str) -> Path:
    job = spool / job_id
    job.mkdir()
    (job / "operation.json").write_text('{"operation":"tex_query"}', encoding="ascii")
    return job


def _mineru_request(job_id: str, *, timeout: float = 5.0) -> dict[str, object]:
    return {
        "protocol_version": 1,
        "job_id": job_id,
        "method": "auto",
        "backend": "hybrid-engine",
        "effort": "medium",
        "timeout_seconds": timeout,
    }


def test_health_and_capabilities_require_bearer_authentication(running_server) -> None:
    _server, base_url = running_server

    status, rejected = _request(base_url, "/v1/health", token="wrong")
    assert status == 401
    assert rejected == {
        "protocol_version": 1,
        "status": "rejected",
        "code": "invalid_authentication",
    }

    status, health = _request(base_url, "/v1/health")
    assert status == 200
    assert health == {"protocol_version": 1, "status": "ok"}
    status, capabilities = _request(base_url, "/v1/capabilities")
    assert status == 200
    mineru = MineruCapability.model_validate(capabilities["mineru"])
    assert mineru.available
    assert mineru.version == "1.2.3"
    assert mineru.configured_path == str(_server.configuration.mineru.configured_path)
    assert mineru.executable == _server.configuration.mineru.executable
    assert mineru.attempts[-1].candidate == mineru.executable
    assert capabilities["tex"] == {
        name: {"available": False, "version": None}
        for name in ("pdflatex", "lualatex", "synctex")
    }


def test_mineru_job_publishes_only_complete_fixed_result(running_server) -> None:
    server, base_url = running_server
    job_id = "0123456789abcdef0123456789abcdef"
    job = _publish_mineru_job(server.configuration.spool_root, job_id)

    status, response = _request(
        base_url, "/v1/jobs/mineru", payload=_mineru_request(job_id)
    )

    assert status == 200
    assert response == {
        "protocol_version": 1,
        "job_id": job_id,
        "status": "succeeded",
        "code": "mineru_succeeded",
        "result_member": "result/manifest.json",
    }
    assert json.loads((job / "result" / "manifest.json").read_bytes()) == {
        "operation": "mineru",
        "status": "succeeded",
        "artifacts": [
            "result/source.md",
            "result/source_content_list_v2.json",
        ],
    }
    assert not tuple(job.glob(".result-*"))


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        (
            lambda job, _tmp: (job / "unexpected.txt").write_text("no"),
            "unexpected_spool_member",
        ),
        (
            lambda job, tmp: (job / "input" / "source.pdf").symlink_to(
                tmp / "outside.pdf"
            ),
            "unsafe_spool_member",
        ),
    ],
)
def test_mineru_rejects_unexpected_and_linked_input(
    running_server, tmp_path: Path, mutation, expected_code: str
) -> None:
    server, base_url = running_server
    job_id = "abcdef0123456789abcdef0123456789"
    job = _publish_mineru_job(server.configuration.spool_root, job_id)
    if expected_code == "unsafe_spool_member":
        (tmp_path / "outside.pdf").write_bytes(b"outside")
        (job / "input" / "source.pdf").unlink()
    mutation(job, tmp_path)

    _status, response = _request(
        base_url, "/v1/jobs/mineru", payload=_mineru_request(job_id)
    )

    assert response["status"] == "rejected"
    assert response["code"] == expected_code
    assert not (job / "result").exists()


def test_operation_specific_schema_rejects_unknown_options_and_traversal(
    running_server,
) -> None:
    _server, base_url = running_server
    malformed = _mineru_request("0123456789abcdef0123456789abcdef")
    malformed["executable"] = "/bin/true"
    status, response = _request(base_url, "/v1/jobs/mineru", payload=malformed)
    assert status == 400
    assert response["code"] == "invalid_request"

    tex_request = {
        "protocol_version": 1,
        "job_id": "0123456789abcdef0123456789abcdef",
        "phase": "aux",
        "engine": "pdflatex",
        "target_member": "../main.tex",
        "timeout_seconds": 1,
        "queries": [],
        "artifact_job_id": None,
        "artifact_id": None,
    }
    status, response = _request(base_url, "/v1/jobs/tex", payload=tex_request)
    assert status == 400
    assert response["code"] == "invalid_member"


def test_tex_synctex_publishes_raw_artifacts_and_query_references(
    tmp_path: Path,
) -> None:
    engine = _executable(
        tmp_path / "pdflatex",
        """#!/usr/bin/python3
from pathlib import Path
import sys
target = Path(sys.argv[-1])
target.with_suffix('.pdf').write_bytes(b'%PDF synthetic')
target.with_suffix('.synctex').write_text('raw synctex', encoding='utf-8')
target.with_suffix('.fls').write_text('INPUT ' + str(target.resolve()), encoding='utf-8')
""",
    )
    synctex = _executable(
        tmp_path / "synctex",
        """#!/usr/bin/python3
print('Page: 3')
""",
    )
    configuration = _configuration(tmp_path / "spool", pdflatex=engine, synctex=synctex)
    job_id = "11111111111111111111111111111111"
    job_root = _publish_tex_job(configuration.spool_root, job_id)
    compile_active = ActiveJob(job_id)
    compile_request = _parse_tex_request(
        {
            "protocol_version": 1,
            "job_id": job_id,
            "phase": "synctex_compile",
            "engine": "pdflatex",
            "target_member": "main.tex",
            "timeout_seconds": 5,
            "queries": [],
            "artifact_job_id": None,
            "artifact_id": None,
        }
    )

    status, code, member = _run_tex(configuration, compile_request, compile_active)
    assert (status, code, member) == (
        "succeeded",
        "tex_succeeded",
        "result/manifest.json",
    )
    compile_manifest = json.loads((job_root / "result" / "manifest.json").read_bytes())
    rogue = job_root / "result" / "unexpected.bin"
    rogue.write_bytes(b"not referenced")
    inspection_source = tmp_path / "inspection-source"
    inspection_source.mkdir()
    with _materialize_tex_input(
        configuration,
        job_id,
        inspection_source,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(RequestRejected, match="artifact_mismatch"):
            _load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    rogue.unlink()

    rogue_directory = job_root / "result" / "unexpected"
    rogue_directory.mkdir()
    directory_inspection = tmp_path / "directory-inspection-source"
    directory_inspection.mkdir()
    with _materialize_tex_input(
        configuration,
        job_id,
        directory_inspection,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(RequestRejected, match="artifact_mismatch"):
            _load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    rogue_directory.rmdir()

    manifest_path = job_root / "result" / "manifest.json"
    execution_source_root = compile_manifest["execution_source_root"]
    compile_manifest["execution_source_root"] = (
        "/"
        + "x" * host_tool_wire.MAX_EXECUTION_SOURCE_ROOT_LENGTH
        + f"/.work-{job_id}-oversized/source"
    )
    manifest_path.write_text(json.dumps(compile_manifest), encoding="utf-8")
    root_inspection = tmp_path / "root-inspection-source"
    root_inspection.mkdir()
    with _materialize_tex_input(
        configuration,
        job_id,
        root_inspection,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(RequestRejected, match="artifact_mismatch"):
            _load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    compile_manifest["execution_source_root"] = execution_source_root

    compile_manifest["artifacts"].append(
        {
            "kind": "fls",
            "source_member": "missing.fls",
            "result_member": "result/artifacts/missing.fls",
        }
    )
    manifest_path.write_text(json.dumps(compile_manifest), encoding="utf-8")
    second_inspection = tmp_path / "second-inspection-source"
    second_inspection.mkdir()
    with _materialize_tex_input(
        configuration,
        job_id,
        second_inspection,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(RequestRejected, match="artifact_mismatch"):
            _load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    compile_manifest["artifacts"].pop()
    manifest_path.write_text(json.dumps(compile_manifest), encoding="utf-8")

    query_job_id = "2" * 32
    query_root = _publish_tex_query_job(configuration.spool_root, query_job_id)
    query_active = ActiveJob(query_job_id)
    request = _parse_tex_request(
        {
            "protocol_version": 1,
            "job_id": query_job_id,
            "phase": "synctex_query",
            "engine": "pdflatex",
            "target_member": "main.tex",
            "timeout_seconds": 5,
            "artifact_job_id": job_id,
            "artifact_id": compile_manifest["artifact_id"],
            "queries": [
                {
                    "object_id": "statement:1",
                    "source_member": "sections/body.tex",
                    "recorder_spelling": "sections/body.tex",
                    "line": 1,
                }
            ],
        }
    )

    status, code, member = _run_tex(configuration, request, query_active)

    assert (status, code, member) == (
        "succeeded",
        "tex_succeeded",
        "result/manifest.json",
    )
    manifest = json.loads((query_root / "result" / "manifest.json").read_bytes())
    assert manifest["target_member"] == "main.tex"
    assert manifest["queries"] == [
        {
            "object_id": "statement:1",
            "result_member": "result/queries/0000.txt",
            "return_code": 0,
        }
    ]
    assert (query_root / "result" / "queries" / "0000.txt").read_text() == "Page: 3\n"
    assert {artifact["kind"] for artifact in compile_manifest["artifacts"]} == {
        "fls",
        "pdf",
        "synctex",
    }
    assert Path(compile_manifest["execution_source_root"]).is_absolute()


def test_deadline_and_cancel_terminate_and_reap_process_group(tmp_path: Path) -> None:
    slow = _executable(
        tmp_path / "mineru",
        """#!/usr/bin/python3
import time
time.sleep(60)
""",
    )
    configuration = _configuration(tmp_path / "spool", mineru=slow)

    timed_out_id = "22222222222222222222222222222222"
    _publish_mineru_job(configuration.spool_root, timed_out_id)
    timed_out_job = ActiveJob(timed_out_id)
    status, code, _member = _run_mineru(
        configuration, _mineru_request(timed_out_id, timeout=0.05), timed_out_job
    )
    assert (status, code) == ("timed_out", "deadline_exceeded")
    assert timed_out_job._process is None
    assert timed_out_job._termination_grace_seconds == 30.0
    assert timed_out_job._kill_grace_seconds == 5.0

    cancelled_id = "33333333333333333333333333333333"
    _publish_mineru_job(configuration.spool_root, cancelled_id)
    cancelled_job = ActiveJob(cancelled_id)
    result: list[tuple[str, str, str | None]] = []
    thread = threading.Thread(
        target=lambda: result.append(
            _run_mineru(configuration, _mineru_request(cancelled_id), cancelled_job)
        )
    )
    thread.start()
    for _ in range(100):
        if cancelled_job._process is not None:
            break
        time.sleep(0.01)
    cancelled_job.request_cancel()
    thread.join(timeout=5)
    assert result == [("cancelled", "job_cancelled", None)]
    assert cancelled_job._process is None


def test_run_process_reaps_owned_group_before_propagating_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptingProcess:
        pid = 12345
        stdout = None
        returncode = None

        def wait(self, *, timeout: float) -> int:
            raise KeyboardInterrupt

        def poll(self) -> None:
            return None

    process = InterruptingProcess()
    settled: list[object] = []
    monkeypatch.setattr(
        process_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(
        process_module,
        "_terminate_and_reap",
        lambda owned, **kwargs: settled.append(owned),
    )

    with pytest.raises(KeyboardInterrupt):
        _run_process(
            ("mineru", "--version"),
            cwd=tmp_path,
            environment={},
            deadline=time.monotonic() + 1.0,
        )

    assert settled == [process]


def test_run_process_protects_first_operation_after_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SpawnedProcess:
        pid = 12345
        stdout = None
        returncode = None

        def poll(self) -> None:
            return None

    process = SpawnedProcess()
    settled: list[object] = []
    monkeypatch.setattr(
        process_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(
        process_module.ActiveJob,
        "attach",
        lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )
    monkeypatch.setattr(
        process_module,
        "_terminate_and_reap",
        lambda owned, **kwargs: settled.append(owned),
    )

    with pytest.raises(KeyboardInterrupt):
        _run_process(
            ("mineru", "--version"),
            cwd=tmp_path,
            environment={},
            deadline=time.monotonic() + 1.0,
            job=ActiveJob("f" * 32),
        )

    assert settled == [process]


def test_run_process_attempts_failed_settlement_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RunningProcess:
        pid = 12345
        stdout = None
        returncode = None

        def poll(self) -> None:
            return None

    process = RunningProcess()
    clock = iter((0.0, 1.0, 2.0))
    settlement_attempts: list[object] = []
    monkeypatch.setattr(
        process_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(process_module.time, "monotonic", lambda: next(clock))

    def fail_settlement(owned: object, **kwargs: object) -> None:
        settlement_attempts.append(owned)
        raise ProcessReapError("injected cleanup failure")

    monkeypatch.setattr(process_module, "_terminate_and_reap", fail_settlement)

    with pytest.raises(ProcessReapError, match="injected cleanup failure"):
        _run_process(
            ("mineru", "--version"),
            cwd=tmp_path,
            environment={},
            deadline=1.5,
            cleanup_deadline=2.5,
        )

    assert settlement_attempts == [process]


def test_process_group_cleanup_honors_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RunningProcess:
        pid = 12345

        def poll(self) -> None:
            return None

    now = [10.0]
    wait_timeouts: list[float] = []
    monkeypatch.setattr(process_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        process_module.time,
        "sleep",
        lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    monkeypatch.setattr(process_module, "_process_group_exists", lambda _pid: True)
    monkeypatch.setattr(process_module, "_signal_process_group", lambda *_args: None)

    def wait(_process: object, timeout: float) -> bool:
        wait_timeouts.append(timeout)
        now[0] += max(timeout, 0.0)
        return False

    monkeypatch.setattr(process_module, "_wait_process", wait)

    with pytest.raises(ProcessReapError, match="could not be reaped"):
        _terminate_and_reap(
            RunningProcess(),
            termination_grace_seconds=0.1,
            kill_grace_seconds=0.1,
            deadline=10.2,
        )

    assert now[0] == pytest.approx(10.2)
    assert wait_timeouts[0] <= 0.1


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group regression")
def test_sigterm_during_boot_probe_reaps_probe_group(tmp_path: Path) -> None:
    installation = tmp_path / "installation"
    candidate = installation / ".venv" / "bin" / "mineru"
    candidate.parent.mkdir(parents=True)
    probe_pid_path = tmp_path / "probe.pid"
    _executable(
        candidate,
        f"""#!/usr/bin/python3
import os
from pathlib import Path
import time
Path({str(probe_pid_path)!r}).write_text(str(os.getpid()), encoding="ascii")
time.sleep(60)
""",
    )
    spool = tmp_path / "spool"
    environment = {
        **os.environ,
        "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
        "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
        "MATH_READER_HOST_TOOL_MINERU_PATH": str(installation),
        "PATH": "",
    }
    agent = subprocess.Popen(
        [sys.executable, "-S", str(AGENT_PATH)],
        cwd=ROOT,
        env=environment,
        start_new_session=True,
    )
    probe_pid: int | None = None
    try:
        for _attempt in range(200):
            if probe_pid_path.exists():
                probe_pid = int(probe_pid_path.read_text(encoding="ascii"))
                break
            if agent.poll() is not None:
                pytest.fail("host-tool agent exited before starting its boot probe")
            time.sleep(0.01)
        assert probe_pid is not None

        agent.send_signal(signal.SIGTERM)
        assert agent.wait(timeout=5) == 0
        for _attempt in range(100):
            try:
                os.kill(probe_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("boot probe process group was not settled")
    finally:
        if agent.poll() is None:
            agent.kill()
            agent.wait(timeout=5)
        if probe_pid is not None:
            try:
                os.killpg(probe_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_cancel_and_result_publication_have_one_terminal_winner() -> None:
    job = ActiveJob("4" * 32)
    publication_started = threading.Event()
    release_publication = threading.Event()
    published: list[bool] = []
    cancelled: list[bool] = []

    def publisher() -> None:
        publication_started.set()
        assert release_publication.wait(2)

    publish_thread = threading.Thread(
        target=lambda: published.append(job.publish_result(publisher))
    )
    publish_thread.start()
    assert publication_started.wait(2)
    cancel_thread = threading.Thread(
        target=lambda: cancelled.append(job.request_cancel())
    )
    cancel_thread.start()
    time.sleep(0.02)
    assert cancel_thread.is_alive()
    release_publication.set()
    publish_thread.join(timeout=2)
    cancel_thread.join(timeout=2)

    assert published == [True]
    assert cancelled == [False]
    assert job.complete("failed") == "succeeded"

    cancelled_first = ActiveJob("5" * 32)
    assert cancelled_first.request_cancel()
    assert not cancelled_first.publish_result(lambda: None)
    assert cancelled_first.complete("succeeded") == "cancelled"


def test_cancel_before_registration_consumes_one_bounded_tombstone() -> None:
    now = [10.0]
    registry = JobRegistry(
        pre_cancel_limit=2,
        pre_cancel_ttl_seconds=5.0,
        monotonic=lambda: now[0],
    )
    first = "1" * 32
    second = "2" * 32
    third = "3" * 32
    fourth = "4" * 32

    assert registry.cancel(first) == "cancelled"
    assert registry.cancel(first) == "cancelled"
    assert registry.begin(first).status == "pre_cancelled"
    assert registry.begin(first).status == "duplicate"

    assert registry.cancel(second) == "cancelled"
    assert registry.cancel(third) == "cancelled"
    assert registry.cancel(fourth) == "cancelled"
    evicted = registry.begin(second)
    assert evicted.status == "admitted"
    assert evicted.job is not None
    registry.finish(evicted.job)
    assert registry.begin(third).status == "pre_cancelled"
    assert registry.begin(fourth).status == "pre_cancelled"

    expired = "5" * 32
    assert registry.cancel(expired) == "cancelled"
    now[0] += 6.0
    admission = registry.begin(expired)
    assert admission.status == "admitted"
    assert admission.job is not None
    registry.finish(admission.job)


def test_http_pre_cancel_prevents_process_and_result_creation(running_server) -> None:
    server, base_url = running_server
    job_id = "9" * 32

    status, response = _request(
        base_url,
        f"/v1/jobs/{job_id}/cancel",
        payload={"protocol_version": 1},
    )
    assert status == 200
    assert response["status"] == "cancelled"
    job = _publish_mineru_job(server.configuration.spool_root, job_id)

    status, response = _request(
        base_url, "/v1/jobs/mineru", payload=_mineru_request(job_id)
    )

    assert status == 200
    assert response["status"] == "cancelled"
    assert response["result_member"] is None
    assert not (job / "result").exists()


def test_cancel_and_begin_linearize_to_one_job_owner() -> None:
    registry = JobRegistry()
    job_id = "b" * 32
    release = threading.Event()
    outcomes: list[str] = []

    def begin_and_finish() -> None:
        admission = registry.begin(job_id)
        outcomes.append(admission.status)
        if admission.job is not None:
            assert release.wait(2)
            admission.job.complete("cancelled")
            registry.finish(admission.job)

    thread = threading.Thread(target=begin_and_finish)
    thread.start()
    while not outcomes:
        time.sleep(0.001)
    cancel_thread = threading.Thread(
        target=lambda: outcomes.append(registry.cancel(job_id))
    )
    cancel_thread.start()
    release.set()
    thread.join(timeout=2)
    cancel_thread.join(timeout=2)

    assert outcomes == ["admitted", "cancelled"]
    assert registry.begin(job_id).status == "duplicate"


def test_unreaped_process_group_is_a_terminal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 12345

        @staticmethod
        def poll() -> None:
            return None

    monkeypatch.setattr(process_module, "_process_group_exists", lambda _pid: True)
    monkeypatch.setattr(process_module, "_signal_process_group", lambda *_args: None)
    monkeypatch.setattr(process_module, "_wait_process", lambda *_args: False)

    with pytest.raises(ProcessReapError, match="could not be reaped"):
        _terminate_and_reap(
            FakeProcess(),
            termination_grace_seconds=0,
            kill_grace_seconds=0,
        )

    active = ActiveJob("a" * 32)
    active.attach(
        FakeProcess(),
        termination_grace_seconds=0,
        kill_grace_seconds=0,
    )
    with pytest.raises(ProcessReapError):
        active.request_cancel()
    assert active.reap_failed.is_set()
    assert active.complete("cancelled") == "failed"


def test_input_materialization_uses_open_descriptors_across_path_swaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configuration = _configuration(tmp_path / "spool")
    mineru_id = "6" * 32
    mineru_job = _publish_mineru_job(configuration.spool_root, mineru_id)
    outside = tmp_path / "outside-mineru"
    outside.mkdir()
    (outside / "source.pdf").write_bytes(b"external")
    original_read = spool_module._read_regular_at
    swapped = False

    def swapping_read(directory_fd, name, *, max_bytes):
        nonlocal swapped
        if name == "source.pdf" and not swapped:
            swapped = True
            (mineru_job / "input").rename(mineru_job / "admitted-input")
            (mineru_job / "input").symlink_to(outside, target_is_directory=True)
        return original_read(directory_fd, name, max_bytes=max_bytes)

    monkeypatch.setattr(spool_module, "_read_regular_at", swapping_read)
    copied_pdf = tmp_path / "copied.pdf"
    with _materialize_mineru_input(
        configuration,
        mineru_id,
        copied_pdf,
    ):
        pass
    assert copied_pdf.read_bytes() == b"%PDF-1.4\nsynthetic"

    tex_id = "7" * 32
    tex_job = _publish_tex_job(configuration.spool_root, tex_id)
    outside_source = tmp_path / "outside-tex"
    outside_source.mkdir()
    (outside_source / "main.tex").write_text("external", encoding="utf-8")
    original_copy = spool_module._copy_tex_tree_from_fd
    tex_swapped = False

    def swapping_copy(source_fd, destination, **kwargs):
        nonlocal tex_swapped
        if not tex_swapped:
            tex_swapped = True
            (tex_job / "input" / "source").rename(tex_job / "input" / "admitted-source")
            (tex_job / "input" / "source").symlink_to(
                outside_source,
                target_is_directory=True,
            )
        return original_copy(source_fd, destination, **kwargs)

    monkeypatch.setattr(spool_module, "_copy_tex_tree_from_fd", swapping_copy)
    copied_source = tmp_path / "copied-source"
    copied_source.mkdir()
    with _materialize_tex_input(
        configuration,
        tex_id,
        copied_source,
        target_member="main.tex",
    ):
        pass
    assert (copied_source / "main.tex").read_text() == "\\input{sections/body}"


def test_result_publication_stays_on_stable_job_fd_during_path_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configuration = _configuration(tmp_path / "spool")
    job_id = "b" * 32
    job = _publish_mineru_job(configuration.spool_root, job_id)
    copied_pdf = tmp_path / "copied.pdf"
    admitted = _materialize_mineru_input(
        configuration,
        job_id,
        copied_pdf,
    )
    outside = tmp_path / "outside-result"
    outside.mkdir()
    displaced_job = configuration.spool_root / ".displaced-job"
    original_write = spool_module._atomic_write_at
    swapped = False

    def swapping_write(directory_fd, name, payload, *, max_bytes):
        nonlocal swapped
        if not swapped:
            swapped = True
            job.rename(displaced_job)
            job.symlink_to(outside, target_is_directory=True)
        return original_write(
            directory_fd,
            name,
            payload,
            max_bytes=max_bytes,
        )

    monkeypatch.setattr(spool_module, "_atomic_write_at", swapping_write)
    with admitted, pytest.raises(RequestRejected, match="job_binding_changed"):
        _publish_result(
            admitted,
            {"source.md": b"markdown"},
            {
                "operation": "mineru",
                "status": "succeeded",
                "artifacts": ["result/source.md"],
            },
        )

    assert not (outside / "result").exists()
    assert not (displaced_job / "result").exists()
    assert not tuple(displaced_job.glob(".result-*"))


def test_load_configuration_recovers_stale_restart_state(tmp_path: Path) -> None:
    spool = tmp_path / "spool"
    spool.mkdir(mode=0o700)
    stale_job_id = "8" * 32
    recent_job_id = "9" * 32
    stale_paths = (
        spool / stale_job_id,
        spool / f".incoming-{stale_job_id}-abandoned",
        spool / f".work-{stale_job_id}-abandoned",
        spool / f".result-{stale_job_id}-abandoned",
    )
    for path in stale_paths:
        path.mkdir()
    recent_job = spool / recent_job_id
    recent_job.mkdir()
    nested_result = recent_job / ".result-abandoned"
    nested_result.mkdir()
    now = time.time()
    old = now - STALE_JOB_SECONDS - 10
    for path in (*stale_paths, nested_result):
        os.utime(path, (old, old))

    load_configuration(
        {
            "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
            "PATH": "",
        }
    )

    assert all(not path.exists() for path in stale_paths)
    assert recent_job.is_dir()
    assert not nested_result.exists()


def test_configured_mineru_project_root_resolves_and_reports_exact_executable(
    tmp_path: Path,
) -> None:
    spool = tmp_path / "spool"
    invalid_environment = {
        "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
        "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
        "MATH_READER_HOST_TOOL_MINERU_PATH": "relative/mineru",
        "PATH": "",
    }
    with pytest.raises(ConfigurationError):
        load_configuration(invalid_environment)

    project = tmp_path / "MinerU project with spaces"
    (project / ".venv" / "bin").mkdir(parents=True)
    mineru = _executable(
        project / ".venv" / "bin" / "mineru",
        """#!/usr/bin/python3
print('MinerU version 3.4.2')
""",
    )
    valid_environment = {
        **invalid_environment,
        "MATH_READER_HOST_TOOL_MINERU_PATH": str(project),
    }
    configuration = load_configuration(valid_environment)
    assert configuration.mineru.version == "3.4.2"
    assert configuration.mineru.executable == str(mineru)
    assert configuration.mineru.response() == {
        "available": True,
        "version": "3.4.2",
        "configured_path": str(project),
        "executable": str(mineru),
        "discovery_source": "configured",
        "attempts": [{"candidate": str(mineru), "diagnostic": "available"}],
        "diagnostic": None,
    }


def test_configured_mineru_directory_uses_bounded_candidate_precedence(
    tmp_path: Path,
) -> None:
    spool = tmp_path / "spool"
    installation = tmp_path / "installation"
    for environment_name in (".venv", "venv"):
        (installation / environment_name / "bin").mkdir(parents=True)
    rejected = _executable(
        installation / ".venv" / "bin" / "mineru",
        "#!/usr/bin/python3\nprint('not a version')\n",
    )
    accepted = _executable(
        installation / "venv" / "bin" / "mineru",
        "#!/usr/bin/python3\nprint('MinerU 7.8.9')\n",
    )

    configuration = load_configuration(
        {
            "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
            "MATH_READER_HOST_TOOL_MINERU_PATH": str(installation),
            "PATH": "",
        }
    )

    assert configuration.mineru.executable == str(accepted)
    assert configuration.mineru.attempts == (
        (str(rejected), "version_unrecognized"),
        (str(accepted), "available"),
    )


def test_hung_first_mineru_candidate_leaves_budget_for_later_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installation = tmp_path / "installation"
    installation.mkdir()
    now = [10.0]
    deadlines: list[float] = []

    def probe(candidate: Path, *, environment: dict[str, str], deadline: float):
        deadlines.append(deadline)
        if len(deadlines) == 1:
            now[0] = deadline
            return "probe_timed_out", None
        return "available", "8.9.0"

    monkeypatch.setattr(tools_module, "_probe_mineru_candidate", probe)
    capability = tools_module._resolve_mineru(
        str(installation),
        search_path="",
        environment={},
        deadline=12.0,
        monotonic=lambda: now[0],
    )

    expected = installation / "venv" / "bin" / "mineru"
    assert capability.executable == str(expected)
    assert capability.version == "8.9.0"
    assert capability.attempts == (
        (str(installation / ".venv" / "bin" / "mineru"), "probe_timed_out"),
        (str(expected), "available"),
    )
    assert deadlines == pytest.approx([10.0 + 2.0 / 3.0, 11.0 + 1.0 / 3.0])
    assert deadlines[-1] < 12.0


def test_mineru_candidate_loop_cannot_exceed_total_boot_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installation = tmp_path / "installation"
    installation.mkdir()
    now = [20.0]
    deadlines: list[float] = []

    def hang(candidate: Path, *, environment: dict[str, str], deadline: float):
        deadlines.append(deadline)
        now[0] = deadline
        return "probe_timed_out", None

    monkeypatch.setattr(tools_module, "_probe_mineru_candidate", hang)
    capability = tools_module._resolve_mineru(
        str(installation),
        search_path="",
        environment={},
        deadline=22.0,
        monotonic=lambda: now[0],
    )

    assert deadlines == pytest.approx([20.0 + 2.0 / 3.0, 21.0 + 1.0 / 3.0, 22.0])
    assert now[0] == 22.0
    assert capability.executable is None
    assert capability.version is None
    assert capability.diagnostic == "probe_budget_exhausted"
    assert len(capability.attempts) == 3


def test_configured_mineru_directory_plan_survives_path_mutation_during_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installation = tmp_path / "installation"
    installation.mkdir()
    moved = tmp_path / "installation-moved"
    probes = 0

    def mutate_then_miss(
        candidate: Path, *, environment: dict[str, str], deadline: float
    ) -> tuple[str, None]:
        nonlocal probes
        probes += 1
        if probes == 1:
            installation.rename(moved)
        return "missing", None

    monkeypatch.setattr(tools_module, "_probe_mineru_candidate", mutate_then_miss)

    capability = tools_module._resolve_mineru(
        str(installation),
        search_path="",
        environment={},
        deadline=time.monotonic() + 1.0,
    )

    assert probes == 3
    assert capability.diagnostic == "no_supported_candidate"
    assert capability.attempts == tuple(
        (str(installation / relative), "missing")
        for relative in host_tool_wire.mineru_discovery.MINERU_RELATIVE_LAYOUTS
    )


def test_configured_mineru_exact_file_plan_survives_path_mutation_during_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = _executable(tmp_path / "mineru", "#!/usr/bin/python3\n")
    probes = 0

    def mutate_then_miss(
        candidate: Path, *, environment: dict[str, str], deadline: float
    ) -> tuple[str, None]:
        nonlocal probes
        probes += 1
        executable.unlink()
        executable.mkdir()
        return "missing", None

    monkeypatch.setattr(tools_module, "_probe_mineru_candidate", mutate_then_miss)

    capability = tools_module._resolve_mineru(
        str(executable),
        search_path="",
        environment={},
        deadline=time.monotonic() + 1.0,
    )

    assert probes == 1
    assert capability.diagnostic == "missing"
    assert capability.attempts == ((str(executable), "missing"),)


def test_configured_mineru_venv_root_and_exact_file_are_supported(
    tmp_path: Path,
) -> None:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    mineru = _executable(
        venv / "bin" / "mineru",
        "#!/usr/bin/python3\nprint('MinerU 2.3.4')\n",
    )
    base_environment = {
        "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
        "PATH": "",
    }

    from_venv = load_configuration(
        {
            **base_environment,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(tmp_path / "spool-venv"),
            "MATH_READER_HOST_TOOL_MINERU_PATH": str(venv),
        }
    )
    exact = load_configuration(
        {
            **base_environment,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(tmp_path / "spool-exact"),
            "MATH_READER_HOST_TOOL_MINERU_PATH": str(mineru),
        }
    )

    assert from_venv.mineru.executable == str(mineru)
    assert exact.mineru.executable == str(mineru)
    assert exact.mineru.attempts == ((str(mineru), "available"),)


def test_null_mineru_path_discovers_exact_executable_from_path(
    tmp_path: Path,
) -> None:
    (tmp_path / "bin").mkdir()
    executable = _executable(
        tmp_path / "bin" / "mineru",
        "#!/usr/bin/python3\nprint('MinerU 4.5.6')\n",
    )

    configuration = load_configuration(
        {
            "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(tmp_path / "spool"),
            "PATH": str(executable.parent),
        }
    )

    assert configuration.mineru.executable == str(executable)
    assert configuration.mineru.version == "4.5.6"
    assert configuration.mineru.configured_path is None
    assert configuration.mineru.discovery_source == "path"


def test_existing_unsupported_mineru_path_is_reported_without_candidates(
    tmp_path: Path,
) -> None:
    unsupported = tmp_path / "mineru.fifo"
    os.mkfifo(unsupported)

    configuration = load_configuration(
        {
            "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(tmp_path / "spool"),
            "MATH_READER_HOST_TOOL_MINERU_PATH": str(unsupported),
            "PATH": "",
        }
    )

    assert configuration.mineru.executable is None
    assert configuration.mineru.diagnostic == "configured_path_unsupported"
    assert configuration.mineru.attempts == ()


def test_mineru_missing_empty_and_non_executable_paths_have_distinct_diagnostics(
    tmp_path: Path,
) -> None:
    def resolve(path: Path, name: str) -> ProducedMineruCapability:
        return load_configuration(
            {
                "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
                "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(tmp_path / name),
                "MATH_READER_HOST_TOOL_MINERU_PATH": str(path),
                "PATH": "",
            }
        ).mineru

    missing = resolve(tmp_path / "missing", "spool-missing")
    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    empty = resolve(empty_directory, "spool-empty")
    non_executable_path = tmp_path / "mineru"
    non_executable_path.write_text("#!/usr/bin/python3\n", encoding="utf-8")
    non_executable = resolve(non_executable_path, "spool-non-executable")

    assert missing.diagnostic == "configured_path_missing"
    assert empty.diagnostic == "no_supported_candidate"
    assert non_executable.diagnostic == "not_executable"


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (ProcessOutcome(None, timed_out=True), "probe_timed_out"),
        (ProcessOutcome(9, output=b"MinerU 1.2.3"), "probe_failed"),
        (ProcessOutcome(0, output=b"unknown"), "version_unrecognized"),
        (ProcessOutcome(None), "launch_error"),
    ],
)
def test_mineru_probe_failures_have_distinct_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: ProcessOutcome,
    expected: str,
) -> None:
    mineru = _executable(tmp_path / "mineru", "#!/usr/bin/python3\n")
    monkeypatch.setattr(tools_module, "_run_process", lambda *args, **kwargs: outcome)

    diagnostic, version = tools_module._probe_mineru_candidate(
        mineru, environment={}, deadline=time.monotonic() + 1.0
    )

    assert diagnostic == expected
    assert version is None


def test_mineru_probe_reserves_cleanup_inside_candidate_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mineru = _executable(tmp_path / "mineru", "#!/usr/bin/python3\n")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(tools_module.time, "monotonic", lambda: 10.0)

    def run_process(*args: object, **kwargs: object) -> ProcessOutcome:
        calls.append(kwargs)
        return ProcessOutcome(0, output=b"MinerU 1.2.3")

    monkeypatch.setattr(tools_module, "_run_process", run_process)

    diagnostic, version = tools_module._probe_mineru_candidate(
        mineru, environment={}, deadline=12.0
    )

    reserve = host_tool_wire.MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS
    assert (diagnostic, version) == ("available", "1.2.3")
    assert calls[0]["deadline"] == 12.0 - reserve
    assert calls[0]["cleanup_deadline"] == 12.0
    assert calls[0]["termination_grace_seconds"] == reserve / 2.0
    assert calls[0]["kill_grace_seconds"] == reserve / 2.0


@pytest.mark.parametrize(
    ("suffix", "limit_name"),
    [(".aux", "MAX_TEX_AUX_BYTES"), (".fls", "MAX_TEX_FLS_BYTES")],
)
def test_aux_collection_enforces_the_shared_per_kind_bound(
    tmp_path: Path,
    suffix: str,
    limit_name: str,
) -> None:
    limit = getattr(host_tool_wire, limit_name)
    artifact = tmp_path / f"main{suffix}"
    artifact.write_bytes(b"x" * limit)

    artifacts, descriptions = _collect_aux_artifacts(tmp_path)

    assert list(artifacts.values()) == [b"x" * limit]
    assert descriptions[0]["kind"] == suffix.removeprefix(".")

    artifact.write_bytes(b"x" * (limit + 1))

    with pytest.raises(RequestRejected):
        _collect_aux_artifacts(tmp_path)


def test_complete_tex_result_budget_includes_manifest_pdf_and_synctex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifacts = {
        "artifacts/main.aux": b"aux",
        "artifacts/main.fls": b"fls",
        "artifacts/main.pdf": b"pdf",
        "artifacts/main.synctex": b"synctex",
    }
    manifest = {
        "operation": "tex",
        "status": "succeeded",
        "phase": "synctex_compile",
        "target_member": "main.tex",
        "execution_source_root": "/private/source",
        "artifact_id": "d" * host_tool_wire.JOB_ID_LENGTH,
        "return_code": 0,
        "artifacts": [],
        "queries": [],
    }
    _normalized, manifest_bytes = _result_tree_budget(artifacts, manifest)
    complete_size = len(manifest_bytes) + sum(map(len, artifacts.values()))
    monkeypatch.setattr(spool_module, "MAX_RESULT_BYTES", complete_size - 1)

    with pytest.raises(RequestRejected, match="result_too_large"):
        _result_tree_budget(artifacts, manifest)


def test_result_member_budget_counts_manifest_and_directories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(spool_module, "MAX_RESULT_MEMBERS", 3)

    with pytest.raises(RequestRejected, match="result_too_large"):
        _result_tree_budget(
            {"artifacts/main.aux": b"aux"},
            {"operation": "tex", "status": "succeeded"},
        )
