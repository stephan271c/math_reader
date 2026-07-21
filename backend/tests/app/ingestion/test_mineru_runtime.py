from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import shutil
import signal
import sys
from typing import BinaryIO, cast

import pytest

from app.core.config import Settings
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MINERU_DIAGNOSTIC_TAIL_BYTES,
    MineruExecutionContext,
    MineruExecutableResolver,
    MineruRawRunner,
    MineruRuntimeError,
    MineruRuntimeTimeoutError,
    UnavailableMineruRuntime,
    _run_process,
    _terminate_and_reap,
    capture_process_mineru_readiness,
)
from app.settings.ocr import GlmOcrPreference, MineruOcrPreference


def _ready_runtime(executable: str = "/opt/MinerU Install/bin/mineru"):
    return AvailableMineruRuntime(
        executable=executable,
        version="2.7.1",
        discovery_source="configured",
    )


def _execution_context() -> MineruExecutionContext:
    return MineruExecutionContext(runtime=_ready_runtime())


def test_execution_context_retains_immutable_value_semantics() -> None:
    first = _execution_context()
    second = _execution_context()

    assert first == second
    assert hash(first) == hash(second)
    with pytest.raises((AttributeError, TypeError)):
        first.runtime = _ready_runtime("/other/mineru")  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        first.invocation = second.invocation  # type: ignore[misc]


@pytest.mark.parametrize(
    (
        "soft_limit_seconds",
        "hard_limit_seconds",
        "expected_termination_grace_seconds",
        "expected_kill_grace_seconds",
    ),
    [
        pytest.param(10, 11, 0.5, 0.5, id="one-second-cleanup-budget"),
        pytest.param(10, 40, 25.0, 5.0, id="thirty-second-cleanup-budget"),
        pytest.param(1800, 2100, 30.0, 5.0, id="default-cleanup-budget"),
    ],
)
def test_task_limits_bound_distinct_cleanup_phase_grace_windows(
    soft_limit_seconds: int,
    hard_limit_seconds: int,
    expected_termination_grace_seconds: float,
    expected_kill_grace_seconds: float,
) -> None:
    settings = Settings(
        _env_file=None,
        ocr_task_soft_time_limit_seconds=soft_limit_seconds,
        ocr_task_time_limit_seconds=hard_limit_seconds,
    )

    runner = MineruRawRunner(_execution_context(), settings=settings)

    assert runner.timeout_seconds == float(soft_limit_seconds)
    assert runner.termination_grace_seconds == expected_termination_grace_seconds
    assert runner.kill_grace_seconds == expected_kill_grace_seconds
    assert (
        runner.termination_grace_seconds + runner.kill_grace_seconds
        <= hard_limit_seconds - soft_limit_seconds
    )


def test_runner_retains_identity_semantics_and_hides_owned_state() -> None:
    context = _execution_context()
    settings = Settings(_env_file=None)
    runner = MineruRawRunner(context, settings=settings)
    equivalent_runner = MineruRawRunner(context, settings=settings)
    replacement = MineruExecutionContext(runtime=_ready_runtime("/other/mineru"))

    assert runner is not equivalent_runner
    assert runner != equivalent_runner
    assert len({runner, equivalent_runner}) == 2
    assert hash(runner) == object.__hash__(runner)
    assert runner.execution_context is context
    representation = repr(runner)
    for hidden_value in (
        context.runtime.executable,
        context.runtime.version,
        context.invocation.method,
        context.invocation.backend,
        context.invocation.effort,
        str(runner.timeout_seconds),
        str(runner.termination_grace_seconds),
        str(runner.kill_grace_seconds),
    ):
        assert hidden_value not in representation
    assert "timeout_seconds" not in representation
    assert "termination_grace_seconds" not in representation
    assert "kill_grace_seconds" not in representation
    assert not hasattr(runner, "readiness")
    assert not hasattr(runner, "invocation")
    with pytest.raises((AttributeError, TypeError)):
        runner.execution_context = replacement  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        runner.runtime = replacement.runtime  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        runner.invocation = replacement.invocation  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        runner.timeout_seconds = 1.0  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        runner.termination_grace_seconds = 1.0  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        runner.kill_grace_seconds = 1.0  # type: ignore[misc]


async def test_configured_executable_wins_over_path_and_parses_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def fail_which(name: str) -> str | None:
        pytest.fail(f"PATH discovery called for configured executable: {name}")

    async def fake_run(argv: tuple[str, ...], **kwargs: object):
        calls.append((argv, kwargs))
        return runtime_module._CommandResult(0, "mineru, version 2.7.1")

    monkeypatch.setattr(runtime_module.shutil, "which", fail_which)
    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(
            provider="mineru",
            mineru_executable="/opt/MinerU Install/bin/mineru",
        )
    )

    assert status == _ready_runtime()
    assert calls == [
        (
            ("/opt/MinerU Install/bin/mineru", "--version"),
            {
                "timeout_seconds": 5.0,
                "termination_grace_seconds": 30.0,
                "kill_grace_seconds": 5.0,
            },
        )
    ]


async def test_version_probe_recognizes_version_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run(*args, **kwargs):
        del args, kwargs
        return runtime_module._CommandResult(0, "mineru, version 3.2.1")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
    )

    assert isinstance(status, AvailableMineruRuntime)
    assert status.version == "3.2.1"


@pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
async def test_version_probe_recognizes_either_combined_output_stream(
    tmp_path: Path,
    stream_name: str,
) -> None:
    executable = tmp_path / "MinerU Install" / "mineru"
    executable.parent.mkdir()
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"print('mineru, version 3.2.1', file=sys.{stream_name})\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(
            provider="mineru",
            mineru_executable=str(executable),
        )
    )

    assert isinstance(status, AvailableMineruRuntime)
    assert status.version == "3.2.1"


async def test_path_discovery_and_stable_missing_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime_module.shutil,
        "which",
        lambda name: "/usr/local/bin/mineru" if name == "mineru" else None,
    )

    async def version_run(*args, **kwargs):
        del args, kwargs
        return runtime_module._CommandResult(0, "MinerU version v3.1.0")

    monkeypatch.setattr(runtime_module, "_run_process", version_run)

    found = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable=None)
    )

    assert found == AvailableMineruRuntime(
        executable="/usr/local/bin/mineru",
        version="3.1.0",
        discovery_source="path",
    )

    monkeypatch.setattr(runtime_module.shutil, "which", lambda name: None)
    missing = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable=None)
    )

    assert missing == UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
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

    assert isinstance(status, UnavailableMineruRuntime)
    assert status.attempted_executable == "/missing/mineru"
    assert status.reason == "MinerU executable could not be started."
    assert "host detail" not in status.reason


@pytest.mark.parametrize(
    ("returncode", "output", "reason"),
    [
        (
            9,
            b"private host failure",
            "MinerU version probe exited unsuccessfully.",
        ),
        (
            0,
            b"MinerU development build",
            "MinerU version output was not recognized.",
        ),
    ],
)
async def test_version_probe_failures_are_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    output: bytes,
    reason: str,
) -> None:
    async def fake_run(*args, **kwargs):
        del args, kwargs
        return runtime_module._CommandResult(
            returncode,
            output.decode("utf-8"),
        )

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    status = await MineruExecutableResolver().resolve(
        MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
    )

    assert isinstance(status, UnavailableMineruRuntime)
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

    assert isinstance(status, UnavailableMineruRuntime)
    assert status.reason == "MinerU version probe timed out."


async def test_version_probe_value_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def invalid_argv(*args, **kwargs):
        del args, kwargs
        raise ValueError("internal argv defect")

    monkeypatch.setattr(runtime_module, "_run_process", invalid_argv)

    with pytest.raises(ValueError, match="internal argv defect"):
        await MineruExecutableResolver().resolve(
            MineruOcrPreference(provider="mineru", mineru_executable="/mineru")
        )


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


class _TrackingBytesIO(BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


async def test_direct_process_combines_output_and_returns_bounded_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ImmediateProcess(returncode=7)
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    async def create_process(*argv: str, **kwargs: object):
        calls.append((tuple(argv), kwargs))
        cast(BinaryIO, kwargs["stdout"]).write(
            b"stdout api_key=secret\nstderr detail\n"
        )
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    argv = ("/opt/MinerU Install/bin/mineru", "--version")

    result = await _run_process(
        argv,
        timeout_seconds=1,
        termination_grace_seconds=0.01,
        kill_grace_seconds=0.01,
    )

    assert len(calls) == 1
    called_argv, kwargs = calls[0]
    assert called_argv == argv
    assert kwargs["start_new_session"] is True
    assert "shell" not in kwargs
    assert kwargs["stdout"] is not None
    assert kwargs["stderr"] is asyncio.subprocess.STDOUT
    assert process.wait_calls == 1
    assert result.returncode == 7
    assert result.diagnostic_tail == "stdout api_key=[redacted]\nstderr detail"


async def test_direct_process_reads_only_a_bounded_command_output_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ImmediateProcess(returncode=1)
    output_stream = _TrackingBytesIO()
    omitted_prefix = b"prefix-must-not-be-read-" + (b"x" * MINERU_DIAGNOSTIC_TAIL_BYTES)
    expected_tail = b"tail"

    async def create_process(*argv: str, **kwargs: object):
        del argv
        cast(BinaryIO, kwargs["stdout"]).write(omitted_prefix + expected_tail)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module, "TemporaryFile", lambda: output_stream)

    result = await _run_process(
        ("/mineru", "--version"),
        timeout_seconds=1,
        termination_grace_seconds=0.01,
        kill_grace_seconds=0.01,
    )

    assert len(result.diagnostic_tail.encode()) <= MINERU_DIAGNOSTIC_TAIL_BYTES
    assert "prefix-must-not-be-read" not in result.diagnostic_tail
    assert result.diagnostic_tail.endswith("tail")
    assert output_stream.read_sizes == [MINERU_DIAGNOSTIC_TAIL_BYTES]


def test_diagnostic_tail_remains_bounded_after_expanding_redaction() -> None:
    tail = runtime_module._safe_tail_text(
        ("api_key=x " * 100).encode(),
        tail_bytes=64,
    )

    assert len(tail.encode()) <= 64
    assert "[redacted]" in tail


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
        termination_grace_seconds=0.01,
        kill_grace_seconds=0.01,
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
        termination_grace_seconds=0.001,
        kill_grace_seconds=0.001,
    )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 2


async def test_posix_cleanup_does_not_kill_process_settled_at_grace_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []
    bounded_waits = 0

    async def boundary_wait(*args: object, **kwargs: object) -> bool:
        nonlocal bounded_waits
        del args, kwargs
        bounded_waits += 1
        if bounded_waits == 1:
            process.settle(-15)
        return bounded_waits > 1

    monkeypatch.setattr(runtime_module, "_wait_bounded", boundary_wait)
    monkeypatch.setattr(
        runtime_module.os,
        "killpg",
        lambda pid, sent_signal: sent_signals.append(sent_signal),
    )

    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        termination_grace_seconds=0.01,
        kill_grace_seconds=0.01,
    )

    assert sent_signals == [signal.SIGTERM]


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
            termination_grace_seconds=0.001,
            kill_grace_seconds=0.001,
        )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 2


async def test_process_timeout_escalates_term_to_kill_then_raises_timeout(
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
            timeout_seconds=0.001,
            termination_grace_seconds=0.001,
            kill_grace_seconds=0.001,
        )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 3


async def test_term_phase_and_kill_phase_use_their_distinct_grace_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    observed_timeouts: list[float] = []
    sent_signals: list[signal.Signals] = []

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    async def recording_wait(process: _ControlledProcess, timeout: float) -> bool:
        observed_timeouts.append(timeout)
        if len(observed_timeouts) == 1:
            return False
        await process.wait()
        return True

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            process.settle(-9)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module, "_wait_bounded", recording_wait)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded 0.001 seconds"):
        await _run_process(
            ("/mineru", "--version"),
            timeout_seconds=0.001,
            termination_grace_seconds=30.0,
            kill_grace_seconds=5.0,
        )

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert observed_timeouts == [30.0, 5.0]


async def test_process_cancellation_uses_same_cleanup_then_reraises(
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
            timeout_seconds=30,
            termination_grace_seconds=0.1,
            kill_grace_seconds=0.1,
        )
    )
    await process.wait_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert sent_signals == [signal.SIGTERM]
    assert process.wait_calls == 2


async def test_repeated_cancellation_cannot_interrupt_one_cleanup_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _ControlledProcess()
    sent_signals: list[signal.Signals] = []
    grace_started = asyncio.Event()
    release_grace = asyncio.Event()
    bounded_wait_calls = 0
    cleanup_calls = 0
    real_cleanup = runtime_module._terminate_and_reap

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    async def controlled_wait(*args: object, **kwargs: object) -> bool:
        nonlocal bounded_wait_calls
        del args, kwargs
        bounded_wait_calls += 1
        if bounded_wait_calls == 1:
            grace_started.set()
            await release_grace.wait()
            return False
        await process.wait()
        return True

    async def counted_cleanup(*args: object, **kwargs: object) -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1
        await real_cleanup(*args, **kwargs)  # type: ignore[arg-type]

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            process.settle(-9)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module, "_wait_bounded", controlled_wait)
    monkeypatch.setattr(runtime_module, "_terminate_and_reap", counted_cleanup)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    task = asyncio.create_task(
        _run_process(
            ("/mineru", "--version"),
            timeout_seconds=30,
            termination_grace_seconds=1,
            kill_grace_seconds=1,
        )
    )
    await process.wait_started.wait()
    task.cancel()
    await grace_started.wait()

    task.cancel()
    task.cancel()
    await asyncio.sleep(0)

    assert not task.done()
    assert cleanup_calls == 1
    assert sent_signals == [signal.SIGTERM]

    release_grace.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_calls == 1
    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert bounded_wait_calls == 2


async def test_cancellation_during_timeout_cleanup_waits_for_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TimedOutProcess(_ControlledProcess):
        async def wait(self) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise TimeoutError
            self.wait_started.set()
            await self._settled.wait()
            assert self.returncode is not None
            return self.returncode

    process = _TimedOutProcess()
    sent_signals: list[signal.Signals] = []
    grace_started = asyncio.Event()
    release_grace = asyncio.Event()
    bounded_wait_calls = 0

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    async def controlled_wait(*args: object, **kwargs: object) -> bool:
        nonlocal bounded_wait_calls
        del args, kwargs
        bounded_wait_calls += 1
        if bounded_wait_calls == 1:
            grace_started.set()
            await release_grace.wait()
            return False
        await process.wait()
        return True

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGKILL:
            process.settle(-9)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module, "_wait_bounded", controlled_wait)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    task = asyncio.create_task(
        _run_process(
            ("/mineru", "--version"),
            timeout_seconds=30,
            termination_grace_seconds=1,
            kill_grace_seconds=1,
        )
    )
    await grace_started.wait()

    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()

    release_grace.set()
    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded 30 seconds"):
        await task

    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.wait_calls == 2


@pytest.mark.parametrize("failure_mode", ["cancellation", "timeout"])
async def test_cleanup_failure_takes_precedence_over_original_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    process = _ControlledProcess()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def create_process(*argv: str, **kwargs: object):
        del argv, kwargs
        return process

    async def fail_cleanup(*args: object, **kwargs: object) -> None:
        del args, kwargs
        cleanup_started.set()
        await release_cleanup.wait()
        raise MineruRuntimeError("MinerU process could not be reaped after SIGKILL.")

    if failure_mode == "timeout":

        async def timeout_wait() -> int:
            raise TimeoutError

        process.wait = timeout_wait  # type: ignore[method-assign]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module, "_terminate_and_reap", fail_cleanup)
    task = asyncio.create_task(
        _run_process(
            ("/mineru", "--version"),
            timeout_seconds=30,
            termination_grace_seconds=1,
            kill_grace_seconds=1,
        )
    )
    if failure_mode == "cancellation":
        await process.wait_started.wait()
        task.cancel()
    await cleanup_started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()

    release_cleanup.set()
    with pytest.raises(MineruRuntimeError, match="reaped after SIGKILL"):
        await task


class _OwnedTemporaryDirectory:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __enter__(self) -> str:
        self.root.mkdir()
        return str(self.root)

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        shutil.rmtree(self.root)


async def test_raw_runner_reads_exact_expected_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "job with spaces"
    commands: list[tuple[str, ...]] = []

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs):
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
            '[[{"type":"text","nested":{"names":["one"]}}]]', encoding="utf-8"
        )
        return runtime_module._CommandResult(0, "")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    runner = MineruRawRunner(
        _execution_context(),
        settings=Settings(_env_file=None),
    )

    output = await runner.run_pdf(b"%PDF fixed bytes")

    assert not job_root.exists()
    assert output.markdown == "# Parsed"
    assert output.content_list == [[{"type": "text", "nested": {"names": ["one"]}}]]
    assert not hasattr(output, "metadata")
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


async def test_raw_runner_requires_exact_expected_artifact_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "missing-artifacts"
    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs: object):
        del kwargs
        output_root = Path(argv[argv.index("-o") + 1])
        artifact_root = output_root / "source" / "auto"
        artifact_root.mkdir(parents=True)
        (artifact_root / "source.md").write_text("body", encoding="utf-8")
        (artifact_root / "source_content_list.json").write_text("[]", encoding="utf-8")
        return runtime_module._CommandResult(0, "")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    with pytest.raises(MineruRuntimeError, match="expected output files"):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")


async def test_raw_runner_rejects_malformed_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "malformed-output"
    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs: object):
        del kwargs
        output_root = Path(argv[argv.index("-o") + 1])
        artifact_root = output_root / "source" / "auto"
        artifact_root.mkdir(parents=True)
        (artifact_root / "source.md").write_text("body", encoding="utf-8")
        (artifact_root / "source_content_list.json").write_text("[]", encoding="utf-8")
        (artifact_root / "source_content_list_v2.json").write_text(
            "not-json", encoding="utf-8"
        )
        return runtime_module._CommandResult(0, "")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    with pytest.raises(MineruRuntimeError, match="malformed output"):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")


async def test_raw_runner_rejects_invalid_utf8_markdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "invalid-utf8-output"
    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs: object):
        del kwargs
        output_root = Path(argv[argv.index("-o") + 1])
        artifact_root = output_root / "source" / "auto"
        artifact_root.mkdir(parents=True)
        (artifact_root / "source.md").write_bytes(b"invalid: \xff")
        (artifact_root / "source_content_list_v2.json").write_text(
            "[]", encoding="utf-8"
        )
        return runtime_module._CommandResult(0, "")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)

    with pytest.raises(MineruRuntimeError, match="malformed output"):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")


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
        "_run_process",
        lambda *args, **kwargs: asyncio.sleep(
            0, result=runtime_module._CommandResult(4, "failure detail")
        ),
    )

    with pytest.raises(MineruRuntimeError, match=r"status 4\.$"):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")

    assert not job_root.exists()
    assert warnings == [
        "MinerU execution failed with status 4. Output tail: failure detail"
    ]


async def test_runner_spawn_failure_is_wrapped_and_cleans_job_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "spawn-failed-job"

    async def fail_start(*args: object, **kwargs: object):
        del args, kwargs
        raise OSError("could not spawn")

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )
    monkeypatch.setattr(runtime_module, "_run_process", fail_start)

    with pytest.raises(
        MineruRuntimeError,
        match=r"^MinerU executable could not be started\.$",
    ):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")

    assert not job_root.exists()


async def test_runner_value_error_propagates_and_cleans_job_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_root = tmp_path / "invalid-argv-job"

    async def invalid_argv(*args: object, **kwargs: object):
        del args, kwargs
        raise ValueError("internal argv defect")

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )
    monkeypatch.setattr(runtime_module, "_run_process", invalid_argv)

    with pytest.raises(ValueError, match="internal argv defect"):
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")

    assert not job_root.exists()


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
        await MineruRawRunner(
            _execution_context(),
            settings=Settings(_env_file=None),
        ).run_pdf(b"pdf")

    assert not job_root.exists()
