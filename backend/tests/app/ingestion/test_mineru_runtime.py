from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import signal
import sys

import pytest

from app.core.config import Settings
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.ingestion.ocr_providers.mineru_runtime import (
    MineruExecutableResolver,
    MineruInvocationSettings,
    MineruRawRunner,
    MineruRuntimeError,
    MineruRuntimeTimeoutError,
    _discover_raw_output,
    _run_process,
    _terminate_and_reap,
    capture_process_mineru_readiness,
)
from app.settings.ocr import (
    GlmOcrPreference,
    MineruOcrPreference,
    MineruRuntimeStatus,
)


def _ready_runtime(executable: str = "/opt/MinerU Install/bin/mineru"):
    return MineruRuntimeStatus(
        available=True,
        executable=executable,
        version="2.7.1",
        discovery_source="configured",
        reason=None,
    )


async def test_configured_executable_wins_over_path_and_parses_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def fail_which(name: str) -> str | None:
        pytest.fail(f"PATH discovery called for configured executable: {name}")

    async def fake_run(argv: tuple[str, ...], **kwargs):
        del kwargs
        calls.append(argv)
        return runtime_module._CompletedProcess(0, "mineru, version 2.7.1", "")

    monkeypatch.setattr(runtime_module.shutil, "which", fail_which)
    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/opt/MinerU Install/bin/mineru",
        )
    )

    assert status == _ready_runtime()
    assert calls == [("/opt/MinerU Install/bin/mineru", "--version")]


async def test_version_probe_recognizes_version_in_stderr_when_stdout_has_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run(*args, **kwargs):
        del args, kwargs
        return runtime_module._CompletedProcess(
            0,
            "MinerU diagnostic banner without a version",
            "mineru, version 3.2.1",
        )

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
    )

    assert status is not None
    assert status.available is True
    assert status.version == "3.2.1"


async def test_path_discovery_and_stable_missing_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime_module.shutil,
        "which",
        lambda name: "/usr/local/bin/mineru" if name == "mineru" else None,
    )
    monkeypatch.setattr(
        runtime_module,
        "_run_process",
        lambda *args, **kwargs: asyncio.sleep(
            0,
            result=runtime_module._CompletedProcess(0, "MinerU version v3.1.0", ""),
        ),
    )

    found = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable=None)
    )

    assert found == MineruRuntimeStatus(
        available=True,
        executable="/usr/local/bin/mineru",
        version="3.1.0",
        discovery_source="path",
        reason=None,
    )

    monkeypatch.setattr(runtime_module.shutil, "which", lambda name: None)
    missing = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable=None)
    )

    assert missing == MineruRuntimeStatus(
        available=False,
        executable=None,
        version=None,
        discovery_source="path",
        reason="MinerU executable was not found on PATH.",
    )


async def test_configured_failure_never_falls_back_to_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_start(argv: tuple[str, ...], **kwargs):
        del argv, kwargs
        raise FileNotFoundError("host detail must not escape")

    monkeypatch.setattr(runtime_module, "_run_process", fail_start)
    monkeypatch.setattr(
        runtime_module.shutil,
        "which",
        lambda name: pytest.fail(f"unexpected PATH lookup: {name}"),
    )

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/missing/mineru",
        )
    )

    assert status is not None
    assert status.available is False
    assert status.executable == "/missing/mineru"
    assert status.reason == "MinerU executable could not be started."
    assert "host detail" not in status.reason


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (
            runtime_module._CompletedProcess(9, "", "private host failure"),
            "MinerU version probe exited unsuccessfully.",
        ),
        (
            runtime_module._CompletedProcess(0, "MinerU development build", ""),
            "MinerU version output was not recognized.",
        ),
    ],
)
async def test_version_probe_failures_are_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    result: runtime_module._CompletedProcess,
    reason: str,
) -> None:
    async def fake_run(*args, **kwargs):
        del args, kwargs
        return result

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
    )

    assert status is not None
    assert status.available is False
    assert status.reason == reason
    assert "private host failure" not in status.reason


async def test_version_probe_timeout_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def timeout(*args, **kwargs):
        del args, kwargs
        raise MineruRuntimeTimeoutError("internal timeout detail")

    monkeypatch.setattr(runtime_module, "_run_process", timeout)
    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
    )

    assert status is not None
    assert status.reason == "MinerU version probe timed out."


async def test_inactive_glm_is_cached_without_resolving_mineru() -> None:
    class _Resolver:
        calls = 0

        async def resolve(self, preference):
            del preference
            self.calls += 1
            pytest.fail("GLM boot must not enter MinerU resolution")

    resolver = _Resolver()
    first = await capture_process_mineru_readiness(
        GlmOcrPreference(provider="glmocr"),
        resolver=resolver,
    )
    second = await capture_process_mineru_readiness(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        resolver=resolver,
    )

    assert first is None
    assert second is None
    assert resolver.calls == 0


class _ControlledProcess:
    def __init__(self) -> None:
        self.pid = 4321
        self.returncode: int | None = None
        self.wait_calls = 0
        self.wait_started = asyncio.Event()
        self._settled = asyncio.Event()

    async def wait(self) -> int:
        self.wait_calls += 1
        self.wait_started.set()
        await self._settled.wait()
        assert self.returncode is not None
        return self.returncode

    def settle(self, returncode: int) -> None:
        self.returncode = returncode
        self._settled.set()


class _ImmediateProcess:
    def __init__(self, *, returncode: int = 0) -> None:
        self.pid = 4321
        self.returncode = returncode
        self.wait_calls = 0

    async def wait(self) -> int:
        self.wait_calls += 1
        return self.returncode


async def test_direct_process_uses_one_argv_file_redirection_and_exact_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ImmediateProcess()
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    async def create_process(*argv: str, **kwargs: object):
        calls.append((tuple(argv), kwargs))
        stdout = kwargs["stdout"]
        stderr = kwargs["stderr"]
        stdout.write(b"stdout tail")  # type: ignore[union-attr]
        stderr.write(b"stderr tail")  # type: ignore[union-attr]
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    stdout_path = tmp_path / "stdout.log"
    stderr_path = tmp_path / "stderr.log"
    argv = ("/opt/MinerU Install/bin/mineru", "--version")

    completed = await _run_process(
        argv,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        timeout_seconds=1,
        termination_grace_seconds=0.01,
    )

    assert len(calls) == 1
    called_argv, kwargs = calls[0]
    assert called_argv == argv
    assert kwargs["start_new_session"] is True
    assert "shell" not in kwargs
    assert kwargs["stdout"] is not asyncio.subprocess.PIPE
    assert kwargs["stderr"] is not asyncio.subprocess.PIPE
    assert kwargs["stdout"].closed  # type: ignore[union-attr]
    assert kwargs["stderr"].closed  # type: ignore[union-attr]
    assert process.wait_calls == 1
    assert completed == runtime_module._CompletedProcess(
        returncode=0,
        stdout_tail="stdout tail",
        stderr_tail="stderr tail",
    )


async def test_file_redirection_handles_output_larger_than_pipe_capacity(
    tmp_path: Path,
) -> None:
    stdout_path = tmp_path / "stdout.log"
    stderr_path = tmp_path / "stderr.log"
    output_bytes = 256 * 1024
    script = (
        "import sys; "
        f"sys.stdout.buffer.write(b'\\xff' * {output_bytes} + b'stdout-end'); "
        f"sys.stderr.buffer.write(b'\\xfe' * {output_bytes} + b'stderr-end')"
    )

    completed = await _run_process(
        (sys.executable, "-c", script),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        timeout_seconds=5,
        termination_grace_seconds=0.1,
    )

    assert completed.returncode == 0
    assert completed.stdout_tail.endswith("stdout-end")
    assert completed.stderr_tail.endswith("stderr-end")
    assert (
        len(completed.stdout_tail.encode())
        <= runtime_module.MINERU_DIAGNOSTIC_TAIL_BYTES
    )
    assert (
        len(completed.stderr_tail.encode())
        <= runtime_module.MINERU_DIAGNOSTIC_TAIL_BYTES
    )
    assert stdout_path.stat().st_size > output_bytes
    assert stderr_path.stat().st_size > output_bytes


async def test_process_diagnostic_tails_redact_credentials_within_final_byte_bound(
    tmp_path: Path,
) -> None:
    stdout_path = tmp_path / "stdout.log"
    stderr_path = tmp_path / "stderr.log"
    script = (
        "import sys; "
        "sys.stdout.write('api_key=x ' * 12); "
        "sys.stderr.write('Authorization: Bearer stderr-secret "
        "api_key=stderr-api-secret "
        "https://mineru-user:mineru-password@example.com/path')"
    )

    completed = await _run_process(
        (sys.executable, "-c", script),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        timeout_seconds=5,
        termination_grace_seconds=0.1,
        diagnostic_tail_bytes=128,
    )

    assert completed.returncode == 0
    assert "api_key=x" not in completed.stdout_tail
    assert "stderr-secret" not in completed.stderr_tail
    assert "stderr-api-secret" not in completed.stderr_tail
    assert "mineru-user" not in completed.stderr_tail
    assert "mineru-password" not in completed.stderr_tail
    assert "[redacted]" in completed.stdout_tail
    assert "Authorization: [redacted]" in completed.stderr_tail
    assert "api_key=[redacted]" in completed.stderr_tail
    assert "https://[redacted]@example.com/path" in completed.stderr_tail
    assert 0 < completed.stdout_tail.count("[redacted]") < 12
    assert len(completed.stdout_tail.encode("utf-8")) <= 128
    assert len(completed.stderr_tail.encode("utf-8")) <= 128


async def test_posix_cleanup_sends_term_once_and_reaps_cooperative_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGTERM:
            process.settle(-15)

    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        grace_seconds=0.01,
    )

    assert sent_signals == [signal.SIGTERM]
    assert process.wait_calls == 1


async def test_posix_cleanup_escalates_once_and_awaits_after_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            process.settle(-9)

    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        grace_seconds=0.001,
    )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 2


async def test_posix_cleanup_reports_unreapable_process_after_sigkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)

    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)

    with pytest.raises(MineruRuntimeError, match="reaped after SIGKILL"):
        await _terminate_and_reap(
            process,  # type: ignore[arg-type]
            grace_seconds=0.001,
        )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 2


async def test_process_timeout_escalates_term_to_kill_then_raises_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            process.settle(-9)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded 0.001 seconds"):
        await _run_process(
            ("/mineru", "--version"),
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            timeout_seconds=0.001,
            termination_grace_seconds=0.001,
        )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 3


async def test_process_cancellation_uses_same_cleanup_then_reraises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGTERM:
            process.settle(-15)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    task = asyncio.create_task(
        _run_process(
            ("/mineru", "--version"),
            stdout_path=tmp_path / "stdout.log",
            stderr_path=tmp_path / "stderr.log",
            timeout_seconds=30,
            termination_grace_seconds=0.1,
        )
    )
    await process.wait_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert sent_signals == [signal.SIGTERM]
    assert process.wait_calls == 2


def test_command_preserves_posix_paths_with_spaces_as_single_arguments() -> None:
    executable = "/opt/MinerU Install/bin/mineru"
    input_path = Path("/tmp/OCR Jobs/source.pdf")
    output_root = Path("/tmp/OCR Jobs/output")
    runner = MineruRawRunner(
        _ready_runtime(executable),
        settings=Settings(_env_file=None),
    )

    command = runner._command(input_path=input_path, output_root=output_root)

    assert command == (
        executable,
        "-p",
        str(input_path),
        "-o",
        str(output_root),
        "-m",
        "auto",
        "-b",
        "hybrid-engine",
        "--effort",
        "medium",
    )


class _OwnedTemporaryDirectory:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __enter__(self) -> str:
        self.root.mkdir()
        return str(self.root)

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        shutil.rmtree(self.root)


async def test_raw_runner_uses_exact_flags_and_keeps_outputs_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "job with spaces"
    commands: list[tuple[str, ...]] = []
    process_finished = False
    discovery_called = False
    real_discover = runtime_module._discover_raw_output

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs):
        nonlocal process_finished
        del kwargs
        commands.append(argv)
        input_path = Path(argv[argv.index("-p") + 1])
        output_root = Path(argv[argv.index("-o") + 1])
        assert input_path.name == "source.pdf"
        assert input_path.read_bytes() == b"%PDF fixed bytes"
        nested = output_root / "source" / "auto"
        nested.mkdir(parents=True)
        (nested / "source.md").write_text("# Parsed", encoding="utf-8")
        (nested / "source_content_list.json").write_text(
            '[{"type":"text"}]', encoding="utf-8"
        )
        (nested / "source_content_list_v2.json").write_text(
            '[[{"type":"text"}]]', encoding="utf-8"
        )
        process_finished = True
        return runtime_module._CompletedProcess(0, "done", "")

    def checked_discover(*args, **kwargs):
        nonlocal discovery_called
        assert process_finished
        discovery_called = True
        return real_discover(*args, **kwargs)

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    monkeypatch.setattr(runtime_module, "_discover_raw_output", checked_discover)
    runner = MineruRawRunner(
        _ready_runtime(),
        settings=Settings(_env_file=None),
    )

    async with runner.run_pdf(b"%PDF fixed bytes") as output:
        markdown_path = output.markdown_path
        content_list_path = output.content_list_path
        assert markdown_path.exists()
        assert content_list_path.name == "source_content_list_v2.json"
        assert output.metadata.content_list_version == "v2"
        assert output.metadata.observability_fields() == {
            "ocr_provider": "mineru",
            "ocr_provider_version": "2.7.1",
            "ocr_method": "auto",
            "ocr_backend": "hybrid-engine",
            "ocr_effort": "medium",
            "ocr_content_list_version": "v2",
        }

    assert not job_root.exists()
    assert not markdown_path.exists()
    assert discovery_called
    with pytest.raises(RuntimeError, match="no longer in its owning scope"):
        _ = output.markdown_path
    assert commands == [
        (
            "/opt/MinerU Install/bin/mineru",
            "-p",
            str(job_root / "source.pdf"),
            "-o",
            str(job_root / "output"),
            "-m",
            "auto",
            "-b",
            "hybrid-engine",
            "--effort",
            "medium",
        )
    ]


def test_raw_output_requires_v2_and_never_reads_colocated_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    nested = output_root / "nested"
    nested.mkdir(parents=True)
    (nested / "source.md").write_text("# Parsed", encoding="utf-8")
    (nested / "source_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
    )

    def fail_open(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("raw-output discovery opened a selected output file")

    monkeypatch.setattr(Path, "open", fail_open)

    with pytest.raises(MineruRuntimeError, match="co-located Markdown and v2"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_does_not_fall_back_when_v2_path_is_unsafe(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / "source_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
    )
    (output_root / "source_content_list_v2.json").mkdir()

    with pytest.raises(MineruRuntimeError, match="v2.*safe regular file"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_reports_missing_required_files(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()

    with pytest.raises(MineruRuntimeError, match="co-located Markdown"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


@pytest.mark.parametrize("content", ["not-json", "[]", "[[42]]"])
def test_raw_output_discovery_leaves_v2_semantics_to_adapter_without_reading(
    tmp_path: Path,
    content: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / "source_content_list_v2.json").write_text(content, encoding="utf-8")

    def fail_open(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("raw-output discovery opened a selected output file")

    monkeypatch.setattr(Path, "open", fail_open)

    descriptor = _discover_raw_output(
        output_root,
        job_root=tmp_path,
        version="2.7.1",
        invocation=MineruInvocationSettings(),
    )

    assert descriptor.metadata.content_list_version == "v2"


def test_raw_output_discovery_does_not_read_valid_selected_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / "source_content_list_v2.json").write_text("[[]]", encoding="utf-8")

    def fail_open(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("raw-output discovery opened a selected output file")

    monkeypatch.setattr(Path, "open", fail_open)

    descriptor = _discover_raw_output(
        output_root,
        job_root=tmp_path,
        version="2.7.1",
        invocation=MineruInvocationSettings(),
    )

    assert descriptor.markdown_path.name == "source.md"
    assert descriptor.content_list_path.name == "source_content_list_v2.json"


def test_raw_output_rejects_oversized_selected_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("four", encoding="utf-8")
    (output_root / "source_content_list_v2.json").write_text("[[]]", encoding="utf-8")
    monkeypatch.setattr(runtime_module, "MINERU_MAX_MARKDOWN_BYTES", 3)

    with pytest.raises(MineruRuntimeError, match="Markdown.*3-byte limit"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_rejects_symlink_replacement_of_owned_output_root(
    tmp_path: Path,
) -> None:
    job_root = tmp_path / "job"
    job_root.mkdir()
    external_output = tmp_path / "external"
    external_output.mkdir()
    (external_output / "source.md").write_text("# Parsed", encoding="utf-8")
    (external_output / "source_content_list_v2.json").write_text(
        "[[]]", encoding="utf-8"
    )
    output_root = job_root / "output"
    output_root.mkdir()
    output_root.rmdir()
    output_root.symlink_to(external_output, target_is_directory=True)

    with pytest.raises(MineruRuntimeError, match="safe owned directory"):
        _discover_raw_output(
            output_root,
            job_root=job_root,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_rejects_ambiguous_documents(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    for name in ("first", "second"):
        nested = output_root / name
        nested.mkdir(parents=True)
        (nested / "source.md").write_text("# Parsed", encoding="utf-8")
        (nested / "source_content_list_v2.json").write_text("[[]]", encoding="utf-8")

    with pytest.raises(MineruRuntimeError, match="multiple matching documents"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_bounds_recursive_entry_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "first").write_text("x", encoding="utf-8")
    (output_root / "second").write_text("x", encoding="utf-8")
    monkeypatch.setattr(runtime_module, "MINERU_MAX_OUTPUT_ENTRIES", 1)

    with pytest.raises(MineruRuntimeError, match="too many filesystem entries"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


def test_raw_output_bounds_recursive_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_root = tmp_path / "output"
    nested = output_root / "one" / "two"
    nested.mkdir(parents=True)
    monkeypatch.setattr(runtime_module, "MINERU_MAX_OUTPUT_DEPTH", 1)

    with pytest.raises(MineruRuntimeError, match="maximum traversal depth"):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


async def test_runner_failure_still_cleans_job_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "failed-job"
    warnings: list[str] = []

    def capture_warning(message: str, *args, **kwargs) -> None:
        del kwargs
        warnings.append(message % args)

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )
    monkeypatch.setattr(runtime_module.logger, "warning", capture_warning)
    monkeypatch.setattr(
        runtime_module,
        "_discover_raw_output",
        lambda *args, **kwargs: pytest.fail(
            f"output discovery ran after failed process: {args!r} {kwargs!r}"
        ),
    )
    monkeypatch.setattr(
        runtime_module,
        "_run_process",
        lambda *args, **kwargs: asyncio.sleep(
            0,
            result=runtime_module._CompletedProcess(4, "", "private host detail"),
        ),
    )

    with pytest.raises(MineruRuntimeError, match=r"status 4\.$") as exc_info:
        async with MineruRawRunner(
            _ready_runtime(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf"):
            pytest.fail("failed MinerU run yielded output")

    assert not job_root.exists()
    assert "private host detail" not in str(exc_info.value)
    assert warnings == [
        "MinerU execution failed with status 4. Diagnostic tail: private host detail"
    ]


async def test_runner_spawn_failure_is_public_safe_and_logs_bounded_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "spawn-failed-job"
    warnings: list[tuple[str, dict[str, object]]] = []

    def capture_warning(message: str, *args: object, **kwargs: object) -> None:
        warnings.append((message % args, kwargs))

    async def fail_start(*args: object, **kwargs: object):
        del args, kwargs
        raise OSError(
            "x" * 5000
            + "\n\t\x00Authorization: Bearer spawn-secret "
            + "api_key=spawn-api-secret "
            + "https://mineru-user:mineru-password@example.com/path"
        )

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )
    monkeypatch.setattr(runtime_module.logger, "warning", capture_warning)
    monkeypatch.setattr(runtime_module, "_run_process", fail_start)

    with pytest.raises(
        MineruRuntimeError,
        match=r"^MinerU executable could not be started\.$",
    ) as exc_info:
        async with MineruRawRunner(
            _ready_runtime(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf"):
            pytest.fail("failed MinerU spawn yielded output")

    assert not job_root.exists()
    assert "private host detail" not in str(exc_info.value)
    assert len(warnings) == 1
    warning, kwargs = warnings[0]
    assert warning.startswith(
        "MinerU executable could not be started. Backend detail: "
    )
    assert warning.endswith("https://[redacted]@example.com/path")
    assert "Authorization: [redacted]" in warning
    assert "api_key=[redacted]" in warning
    assert "spawn-secret" not in warning
    assert "spawn-api-secret" not in warning
    assert "mineru-user" not in warning
    assert "mineru-password" not in warning
    assert "spawn-secret" not in str(exc_info.value)
    assert "spawn-api-secret" not in str(exc_info.value)
    assert "mineru-user" not in str(exc_info.value)
    assert "mineru-password" not in str(exc_info.value)
    assert "\x00" not in warning
    assert "\n" not in warning
    assert "\t" not in warning
    assert len(warning.encode("utf-8")) <= (
        runtime_module.MINERU_DIAGNOSTIC_TAIL_BYTES + 64
    )
    assert "exc_info" not in kwargs


async def test_runner_timeout_still_cleans_job_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "timed-out-job"
    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def timeout(*args, **kwargs):
        del args, kwargs
        raise MineruRuntimeTimeoutError("MinerU execution exceeded 1 second.")

    monkeypatch.setattr(runtime_module, "_run_process", timeout)

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded"):
        async with MineruRawRunner(
            _ready_runtime(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf"):
            pytest.fail("timed-out MinerU run yielded output")

    assert not job_root.exists()
