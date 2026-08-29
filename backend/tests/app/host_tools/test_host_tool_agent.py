from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
from types import ModuleType
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import host_tool_wire


ROOT = Path(__file__).resolve().parents[4]
AGENT_PATH = ROOT / "scripts" / "host_tool_agent.py"


def _load_agent() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "host_tool_agent_under_test", AGENT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


agent = _load_agent()
pytestmark = pytest.mark.loopback


def test_agent_imports_shared_wire_limits_and_paths() -> None:
    assert agent.PROTOCOL_VERSION == host_tool_wire.PROTOCOL_VERSION
    assert agent.MAX_REQUEST_BYTES == host_tool_wire.MAX_HTTP_BYTES
    assert (
        agent.MAX_SYNCTEX_QUERY_OUTPUT_BYTES
        == host_tool_wire.MAX_SYNCTEX_QUERY_OUTPUT_BYTES
    )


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
            agent.ToolCapability(str(path), "1.2.3")
            if path
            else agent.ToolCapability(None, None)
        )

    return agent.Configuration(
        "127.0.0.1",
        0,
        "t" * 32,
        spool,
        capability(mineru),
        capability(pdflatex),
        capability(lualatex),
        capability(synctex),
    )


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
    server = agent.HostToolServer(_configuration(tmp_path / "spool", mineru=mineru))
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
    assert capabilities["mineru"] == {"available": True, "version": "1.2.3"}
    assert "executable" not in json.dumps(capabilities)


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
    compile_active = agent.ActiveJob(job_id)
    compile_request = agent._parse_tex_request(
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

    status, code, member = agent._run_tex(
        configuration, compile_request, compile_active
    )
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
    with agent._materialize_tex_input(
        configuration,
        job_id,
        inspection_source,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(agent.RequestRejected, match="artifact_mismatch"):
            agent._load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    rogue.unlink()

    manifest_path = job_root / "result" / "manifest.json"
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
    with agent._materialize_tex_input(
        configuration,
        job_id,
        second_inspection,
        target_member="main.tex",
        allow_result=True,
    ) as admitted:
        with pytest.raises(agent.RequestRejected, match="artifact_mismatch"):
            agent._load_compile_manifest(
                admitted,
                artifact_job_id=job_id,
                artifact_id=compile_manifest["artifact_id"],
                target_member="main.tex",
            )
    compile_manifest["artifacts"].pop()
    manifest_path.write_text(json.dumps(compile_manifest), encoding="utf-8")

    query_job_id = "2" * 32
    query_root = _publish_tex_query_job(configuration.spool_root, query_job_id)
    query_active = agent.ActiveJob(query_job_id)
    request = agent._parse_tex_request(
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

    status, code, member = agent._run_tex(configuration, request, query_active)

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
    timed_out_job = agent.ActiveJob(timed_out_id)
    status, code, _member = agent._run_mineru(
        configuration, _mineru_request(timed_out_id, timeout=0.05), timed_out_job
    )
    assert (status, code) == ("timed_out", "deadline_exceeded")
    assert timed_out_job._process is None
    assert timed_out_job._termination_grace_seconds == 30.0
    assert timed_out_job._kill_grace_seconds == 5.0

    cancelled_id = "33333333333333333333333333333333"
    _publish_mineru_job(configuration.spool_root, cancelled_id)
    cancelled_job = agent.ActiveJob(cancelled_id)
    result: list[tuple[str, str, str | None]] = []
    thread = threading.Thread(
        target=lambda: result.append(
            agent._run_mineru(
                configuration, _mineru_request(cancelled_id), cancelled_job
            )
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


def test_cancel_and_result_publication_have_one_terminal_winner() -> None:
    job = agent.ActiveJob("4" * 32)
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

    cancelled_first = agent.ActiveJob("5" * 32)
    assert cancelled_first.request_cancel()
    assert not cancelled_first.publish_result(lambda: None)
    assert cancelled_first.complete("succeeded") == "cancelled"


def test_cancel_before_registration_consumes_one_bounded_tombstone() -> None:
    now = [10.0]
    registry = agent.JobRegistry(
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
    registry = agent.JobRegistry()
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

    monkeypatch.setattr(agent, "_process_group_exists", lambda _pid: True)
    monkeypatch.setattr(agent, "_signal_process_group", lambda *_args: None)
    monkeypatch.setattr(agent, "_wait_process", lambda *_args: False)

    with pytest.raises(agent.ProcessReapError, match="could not be reaped"):
        agent._terminate_and_reap(
            FakeProcess(),
            termination_grace_seconds=0,
            kill_grace_seconds=0,
        )

    active = agent.ActiveJob("a" * 32)
    active.attach(
        FakeProcess(),
        termination_grace_seconds=0,
        kill_grace_seconds=0,
    )
    with pytest.raises(agent.ProcessReapError):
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
    original_read = agent._read_regular_at
    swapped = False

    def swapping_read(directory_fd, name, *, max_bytes):
        nonlocal swapped
        if name == "source.pdf" and not swapped:
            swapped = True
            (mineru_job / "input").rename(mineru_job / "admitted-input")
            (mineru_job / "input").symlink_to(outside, target_is_directory=True)
        return original_read(directory_fd, name, max_bytes=max_bytes)

    monkeypatch.setattr(agent, "_read_regular_at", swapping_read)
    copied_pdf = tmp_path / "copied.pdf"
    with agent._materialize_mineru_input(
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
    original_copy = agent._copy_tex_tree_from_fd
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

    monkeypatch.setattr(agent, "_copy_tex_tree_from_fd", swapping_copy)
    copied_source = tmp_path / "copied-source"
    copied_source.mkdir()
    with agent._materialize_tex_input(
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
    admitted = agent._materialize_mineru_input(
        configuration,
        job_id,
        copied_pdf,
    )
    outside = tmp_path / "outside-result"
    outside.mkdir()
    displaced_job = configuration.spool_root / ".displaced-job"
    original_write = agent._atomic_write_at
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

    monkeypatch.setattr(agent, "_atomic_write_at", swapping_write)
    with admitted, pytest.raises(agent.RequestRejected, match="job_binding_changed"):
        agent._publish_result(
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
    old = now - agent.STALE_JOB_SECONDS - 10
    for path in (*stale_paths, nested_result):
        os.utime(path, (old, old))

    agent.load_configuration(
        {
            "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
            "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
            "PATH": "",
        }
    )

    assert all(not path.exists() for path in stale_paths)
    assert recent_job.is_dir()
    assert not nested_result.exists()


def test_configured_mineru_must_be_absolute_executable_and_path_is_not_exposed(
    tmp_path: Path,
) -> None:
    spool = tmp_path / "spool"
    invalid_environment = {
        "MATH_READER_HOST_TOOL_TOKEN": "t" * 32,
        "MATH_READER_HOST_TOOL_SPOOL_ROOT": str(spool),
        "MATH_READER_HOST_TOOL_MINERU_EXECUTABLE": "relative/mineru",
        "PATH": "",
    }
    with pytest.raises(agent.ConfigurationError):
        agent.load_configuration(invalid_environment)

    mineru = _executable(
        tmp_path / "mineru",
        """#!/usr/bin/python3
print('MinerU version 3.4.2')
""",
    )
    valid_environment = {
        **invalid_environment,
        "MATH_READER_HOST_TOOL_MINERU_EXECUTABLE": str(mineru),
    }
    configuration = agent.load_configuration(valid_environment)
    assert configuration.mineru.version == "3.4.2"
    assert configuration.mineru.response() == {"available": True, "version": "3.4.2"}
