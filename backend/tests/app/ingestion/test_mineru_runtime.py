from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import signal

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
    _drain_stream,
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


async def test_inactive_glm_is_cached_without_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Resolver:
        calls = 0

        async def resolve(self, preference):
            self.calls += 1
            assert preference.provider == "glmocr"
            return None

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
    assert resolver.calls == 1


async def test_pipe_drain_keeps_only_tail_but_consumes_through_eof() -> None:
    stream = asyncio.StreamReader()
    stream.feed_data(b"discarded-prefix-")
    stream.feed_data(b"retained-tail")
    stream.feed_eof()

    assert await _drain_stream(stream, tail_bytes=13) == "retained-tail"
    assert stream.at_eof()


async def test_delayed_cancelled_drains_settle_before_post_exit_return() -> None:
    settled: set[str] = set()

    async def delayed_after_cancellation(name: str) -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            settled.add(name)
            return f"late {name} tail"

    tasks = (
        asyncio.create_task(delayed_after_cancellation("stdout")),
        asyncio.create_task(delayed_after_cancellation("stderr")),
    )

    tails = await runtime_module._settle_drain_tasks(tasks, timeout_seconds=0.05)

    assert tails == ("late stdout tail", "late stderr tail")
    assert settled == {"stdout", "stderr"}
    assert all(task.done() for task in tasks)


async def test_drain_settlement_stays_owned_during_caller_cancellation() -> None:
    settled: set[str] = set()

    async def delayed_after_cancellation(name: str) -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)
            settled.add(name)
            return name

    drains = (
        asyncio.create_task(delayed_after_cancellation("stdout")),
        asyncio.create_task(delayed_after_cancellation("stderr")),
    )
    settlement = asyncio.create_task(
        runtime_module._settle_drain_tasks(drains, timeout_seconds=30)
    )
    await asyncio.sleep(0)
    settlement.cancel()

    with pytest.raises(asyncio.CancelledError):
        await settlement

    assert settled == {"stdout", "stderr"}
    assert all(task.done() for task in drains)


async def test_drain_cancellation_is_bounded_when_a_reader_ignores_first_cancel() -> (
    None
):
    async def ignore_first_cancel() -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.Event().wait()
        return "unreachable"

    drains = (
        asyncio.create_task(ignore_first_cancel()),
        asyncio.create_task(ignore_first_cancel()),
    )

    started_at = asyncio.get_running_loop().time()
    tails = await runtime_module._settle_drain_tasks(drains, timeout_seconds=0.001)

    assert asyncio.get_running_loop().time() - started_at < 0.3
    assert tails == ("", "")
    assert all(task.cancelled() for task in drains)


class _UncooperativeProcess:
    def __init__(self) -> None:
        self.pid = 4321
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        self._settled = asyncio.Event()

    async def wait(self) -> int:
        self.wait_calls += 1
        await self._settled.wait()
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._settled.set()


class _ImmediateProcess:
    def __init__(self, on_wait=None, *, returncode: int = 0) -> None:
        self.returncode = returncode
        self.killed = False
        self._on_wait = on_wait

    async def wait(self) -> int:
        if self._on_wait is not None:
            self._on_wait()
        return self.returncode

    def kill(self) -> None:
        self.killed = True


async def test_posix_timeout_terminates_process_group_then_kills_and_reaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    signals: list[tuple[int, signal.Signals]] = []

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        signals.append((pid, sent_signal))
        if sent_signal == signal.SIGKILL:
            process.returncode = -9
            process._settled.set()

    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)

    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        platform="posix",
        grace_seconds=0.001,
    )

    assert signals == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]
    assert process.wait_calls >= 2


async def test_windows_uses_taskkill_for_the_root_process_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def settle_root() -> None:
        process.returncode = -9
        process._settled.set()

    async def create_process(*argv: str, **kwargs: object):
        calls.append((tuple(argv), kwargs))
        return _ImmediateProcess(settle_root)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        platform="nt",
        grace_seconds=0.01,
    )

    assert calls == [
        (
            ("taskkill", "/PID", "4321", "/T", "/F"),
            {
                "stdout": asyncio.subprocess.DEVNULL,
                "stderr": asyncio.subprocess.DEVNULL,
            },
        )
    ]
    assert process.terminated is False
    assert process.killed is False


async def test_windows_falls_back_to_direct_terminate_then_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()

    async def unavailable_taskkill(*args: object, **kwargs: object):
        del args, kwargs
        raise FileNotFoundError("taskkill unavailable")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", unavailable_taskkill)

    await _terminate_and_reap(
        process,  # type: ignore[arg-type]
        platform="nt",
        grace_seconds=0.001,
    )

    assert process.terminated is True
    assert process.killed is True
    assert process.wait_calls >= 2


async def test_windows_final_reap_wait_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()

    def kill_without_settling() -> None:
        process.killed = True

    process.kill = kill_without_settling  # type: ignore[method-assign]

    async def unavailable_taskkill(*args: object, **kwargs: object):
        del args, kwargs
        raise FileNotFoundError("taskkill unavailable")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", unavailable_taskkill)

    await asyncio.wait_for(
        _terminate_and_reap(
            process,  # type: ignore[arg-type]
            platform="nt",
            grace_seconds=0.001,
        ),
        timeout=0.1,
    )

    assert process.terminated is True
    assert process.killed is True


async def test_windows_timeout_settles_direct_child_and_owned_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_data(b"stdout tail")
    process.stderr.feed_data(b"stderr tail")
    commands: list[tuple[str, ...]] = []

    async def create_process(*argv: str, **kwargs: object):
        del kwargs
        commands.append(tuple(argv))
        if argv[0] == "taskkill":
            return _ImmediateProcess(returncode=1)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    started_at = asyncio.get_running_loop().time()

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded"):
        await _run_process(
            (r"C:\Program Files\MinerU\mineru.exe", "--version"),
            timeout_seconds=0.001,
            termination_grace_seconds=0.01,
            platform="nt",
        )

    elapsed_seconds = asyncio.get_running_loop().time() - started_at
    assert elapsed_seconds < 0.3
    assert commands == [
        (r"C:\Program Files\MinerU\mineru.exe", "--version"),
        ("taskkill", "/PID", "4321", "/T", "/F"),
    ]
    assert process.terminated is True
    assert process.killed is True
    assert process.wait_calls >= 2


async def test_windows_cancellation_settles_direct_child_and_owned_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    commands: list[tuple[str, ...]] = []

    async def create_process(*argv: str, **kwargs: object):
        del kwargs
        commands.append(tuple(argv))
        if argv[0] == "taskkill":
            return _ImmediateProcess(returncode=1)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    task = asyncio.create_task(
        _run_process(
            (r"C:\Program Files\MinerU\mineru.exe", "--version"),
            timeout_seconds=30,
            termination_grace_seconds=0.01,
            platform="nt",
        )
    )
    await asyncio.sleep(0)
    started_at = asyncio.get_running_loop().time()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    elapsed_seconds = asyncio.get_running_loop().time() - started_at
    assert elapsed_seconds < 0.3
    assert commands == [
        (r"C:\Program Files\MinerU\mineru.exe", "--version"),
        ("taskkill", "/PID", "4321", "/T", "/F"),
    ]
    assert process.terminated is True
    assert process.killed is True


async def test_cancelled_process_is_settled_before_cancellation_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_eof()
    process.stderr.feed_eof()
    created_kwargs: dict[str, object] = {}

    async def create_process(*argv, **kwargs):
        del argv
        created_kwargs.update(kwargs)
        return process

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        if sent_signal == signal.SIGTERM:
            process.returncode = -15
            process._settled.set()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)
    task = asyncio.create_task(
        _run_process(
            ("/mineru", "--version"),
            timeout_seconds=30,
            termination_grace_seconds=0.1,
            platform="posix",
        )
    )
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert process.returncode == -15
    assert process.wait_calls >= 2
    assert created_kwargs["start_new_session"] is True
    assert "shell" not in created_kwargs


async def test_process_timeout_terminates_and_reaps_before_returning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_eof()
    process.stderr.feed_eof()
    sent_signals: list[signal.Signals] = []

    async def create_process(*argv, **kwargs):
        del argv, kwargs
        return process

    def kill_group(pid: int, sent_signal: signal.Signals) -> None:
        assert pid == process.pid
        sent_signals.append(sent_signal)
        if sent_signal == signal.SIGTERM:
            process.returncode = -15
            process._settled.set()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runtime_module.os, "killpg", kill_group)

    with pytest.raises(MineruRuntimeTimeoutError, match="exceeded"):
        await _run_process(
            ("/mineru", "--version"),
            timeout_seconds=0.001,
            termination_grace_seconds=0.1,
            platform="posix",
        )

    assert sent_signals == [signal.SIGTERM]
    assert process.returncode == -15
    assert process.wait_calls >= 2


async def test_process_drain_is_bounded_when_descendant_retains_pipes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_data(b"stdout tail")
    process.stderr.feed_data(b"stderr tail")
    process.returncode = 0
    process._settled.set()

    async def create_process(*argv, **kwargs):
        del argv, kwargs
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    started_at = asyncio.get_running_loop().time()

    completed = await _run_process(
        ("/mineru", "--version"),
        timeout_seconds=0.05,
        termination_grace_seconds=1,
        platform="posix",
    )

    elapsed_seconds = asyncio.get_running_loop().time() - started_at
    assert elapsed_seconds < 0.3
    assert completed.stdout_tail == "stdout tail"
    assert completed.stderr_tail == "stderr tail"


async def test_windows_process_uses_new_process_group_creation_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _UncooperativeProcess()
    process.stdout = asyncio.StreamReader()
    process.stderr = asyncio.StreamReader()
    process.stdout.feed_eof()
    process.stderr.feed_eof()
    process.returncode = 0
    process._settled.set()
    created_kwargs: dict[str, object] = {}

    async def create_process(*argv, **kwargs):
        del argv
        created_kwargs.update(kwargs)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

    completed = await _run_process(
        (r"C:\Program Files\MinerU\mineru.exe", "--version"),
        timeout_seconds=1,
        termination_grace_seconds=0.1,
        platform="nt",
    )

    assert completed.returncode == 0
    assert created_kwargs["creationflags"] == 0x00000200
    assert "start_new_session" not in created_kwargs
    assert "shell" not in created_kwargs


def test_windows_command_preserves_paths_with_spaces_as_single_arguments() -> None:
    executable = r"C:\Program Files\MinerU\mineru.exe"
    input_path = Path(r"C:\OCR Jobs\source.pdf")
    output_root = Path(r"C:\OCR Jobs\output")
    runner = MineruRawRunner(
        _ready_runtime(executable),
        settings=Settings(_env_file=None),
        platform="nt",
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
            '[[{"type":"text"}]]', encoding="utf-8"
        )
        return runtime_module._CompletedProcess(0, "done", "")

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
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


def test_raw_output_falls_back_to_v1(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    nested = output_root / "nested"
    nested.mkdir(parents=True)
    (nested / "source.md").write_text("# Parsed", encoding="utf-8")
    (nested / "source_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
    )

    descriptor = _discover_raw_output(
        output_root,
        job_root=tmp_path,
        version="2.7.1",
        invocation=MineruInvocationSettings(),
    )

    assert descriptor.content_list_path.name == "source_content_list.json"
    assert descriptor.metadata.content_list_version == "v1"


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


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("source_content_list_v2.json", "not-json", "malformed"),
        ("source_content_list_v2.json", "[]", "nonempty list"),
        ("source_content_list.json", "not-json", "malformed"),
        ("source_content_list.json", "[]", "nonempty list"),
    ],
)
def test_raw_output_rejects_invalid_top_level_content_list(
    tmp_path: Path,
    filename: str,
    content: str,
    message: str,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / filename).write_text(content, encoding="utf-8")

    with pytest.raises(MineruRuntimeError, match=message):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


@pytest.mark.parametrize(
    ("filename", "content", "expected_version"),
    [
        ("source_content_list_v2.json", "[[]]", "v2"),
        ("source_content_list_v2.json", "[[{}]]", "v2"),
        (
            "source_content_list_v2.json",
            '[[{"opaque":[42,null,"entry"]}]]',
            "v2",
        ),
        ("source_content_list.json", '[{"opaque":[42,null,"entry"]}]', "v1"),
        ("source_content_list.json", "[42]", "v1"),
    ],
)
def test_raw_output_leaves_entry_and_page_semantics_to_adapter(
    tmp_path: Path,
    filename: str,
    content: str,
    expected_version: str,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / filename).write_text(content, encoding="utf-8")

    descriptor = _discover_raw_output(
        output_root,
        job_root=tmp_path,
        version="2.7.1",
        invocation=MineruInvocationSettings(),
    )

    assert descriptor.metadata.content_list_version == expected_version


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('[{"not":"a page"}]', "must contain page lists"),
        ("[42]", "must contain page lists"),
        ('["page"]', "must contain page lists"),
        ("[null]", "must contain page lists"),
        ("[[42]]", "page entries must be objects"),
        ('[["entry"]]', "page entries must be objects"),
        ("[[null]]", "page entries must be objects"),
    ],
)
def test_raw_output_rejects_malformed_v2_structure(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / "source_content_list_v2.json").write_text(content, encoding="utf-8")

    with pytest.raises(MineruRuntimeError, match=message):
        _discover_raw_output(
            output_root,
            job_root=tmp_path,
            version="2.7.1",
            invocation=MineruInvocationSettings(),
        )


@pytest.mark.parametrize(
    ("v2_content", "message"),
    [
        ("not-json", "malformed"),
        ("[]", "nonempty list"),
        ('[{"not":"a page"}]', "must contain page lists"),
        ("[[42]]", "page entries must be objects"),
    ],
)
def test_raw_output_does_not_fall_back_to_v1_when_present_v2_is_malformed(
    tmp_path: Path,
    v2_content: str,
    message: str,
) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    (output_root / "source.md").write_text("# Parsed", encoding="utf-8")
    (output_root / "source_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
    )
    (output_root / "source_content_list_v2.json").write_text(
        v2_content, encoding="utf-8"
    )

    with pytest.raises(MineruRuntimeError, match=message):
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
    (external_output / "source_content_list.json").write_text(
        '[{"type":"text"}]', encoding="utf-8"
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
        (nested / "source_content_list.json").write_text(
            '[{"type":"text"}]', encoding="utf-8"
        )

    with pytest.raises(MineruRuntimeError, match="multiple matching documents"):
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
        raise OSError("x" * 5000 + "\n\t\x00private host detail")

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
    assert warning.endswith("???private host detail")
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
