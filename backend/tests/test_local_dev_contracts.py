from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess

import pytest

import app.local_dev as local_dev_module
from app.local_dev import (
    CleanupError,
    Command,
    LaunchCommandError,
    LocalDevError,
    LocalDevLauncher,
    LauncherInterruptState,
    ManagedChild,
    build_launch_plan,
)
from app.settings.ocr import (
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_SCRIPT = REPO_ROOT / "scripts" / "dev.sh"
POWERSHELL_SCRIPT = REPO_ROOT / "scripts" / "dev.ps1"
COMPOSE_FILE = REPO_ROOT / "compose.yaml"
README = REPO_ROOT / "README.md"
FRONTEND_README = REPO_ROOT / "frontend" / "README.md"
OCR_ARCHITECTURE = REPO_ROOT / "OCR_refactor.md"


class _FakeProcess:
    def __init__(
        self,
        *,
        pid: int = 12345,
        cooperates: bool = True,
        exit_on_wait: int | None = None,
    ) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.cooperates = cooperates
        self.exit_on_wait = exit_on_wait
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, _sig: int) -> None:
        self.terminate()

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self.cooperates:
            self.returncode = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.returncode is None and self.exit_on_wait is not None:
            self.returncode = self.exit_on_wait
        if self.returncode is None:
            raise subprocess.TimeoutExpired(("fake-process",), timeout)
        assert self.returncode is not None
        return self.returncode


class _FakeWindowsProcess(_FakeProcess):
    def __init__(
        self,
        *,
        pid: int = 12345,
        cooperates: bool = True,
        exit_on_wait: int | None = None,
        events: list[str] | None = None,
        resume_error: Exception | None = None,
        thread_close_error: Exception | None = None,
        process_close_error: Exception | None = None,
    ) -> None:
        super().__init__(pid=pid, cooperates=cooperates, exit_on_wait=exit_on_wait)
        self.process_handle = f"process-{pid}"
        self.events = events if events is not None else []
        self.resume_error = resume_error
        self.thread_close_error = thread_close_error
        self.process_close_error = process_close_error
        self.thread_open = True
        self.process_handle_open = True
        self.resume_calls = 0
        self.thread_close_calls = 0
        self.process_close_calls = 0
        self.signal_calls = 0

    def send_signal(self, _sig: int) -> None:
        self.signal_calls += 1
        self.events.append("graceful")
        if self.cooperates:
            self.returncode = 0

    def terminate(self) -> None:
        self.events.append("terminate-process")
        super().terminate()

    def wait(self, timeout: float | None = None) -> int:
        self.events.append("wait-root")
        return super().wait(timeout)

    def resume_primary_thread(self) -> None:
        self.resume_calls += 1
        self.events.append("resume")
        if self.resume_error is not None:
            raise self.resume_error

    def close_primary_thread(self) -> None:
        if not self.thread_open:
            return
        self.thread_close_calls += 1
        self.events.append("close-thread")
        if self.thread_close_error is not None:
            raise self.thread_close_error
        self.thread_open = False

    def close_process_handle(self) -> None:
        if not self.process_handle_open:
            return
        self.process_close_calls += 1
        self.events.append("close-process")
        if self.process_close_error is not None:
            raise self.process_close_error
        self.process_handle_open = False


class _FakeJob:
    def __init__(
        self,
        process: _FakeProcess,
        *,
        active_processes: int = 1,
        events: list[str] | None = None,
        assign_error: Exception | None = None,
        terminate_error: Exception | None = None,
        query_error: Exception | None = None,
        close_error: Exception | None = None,
        settle_root_on_terminate: bool = True,
    ) -> None:
        self.process = process
        self.active_processes = active_processes
        self.events = events if events is not None else []
        self.assign_error = assign_error
        self.terminate_error = terminate_error
        self.query_error = query_error
        self.close_error = close_error
        self.settle_root_on_terminate = settle_root_on_terminate
        self.assign_calls = 0
        self.terminate_calls = 0
        self.query_calls = 0
        self.close_calls = 0

    def assign(self, process_handle: object) -> None:
        self.assign_calls += 1
        self.events.append("assign")
        assert process_handle == getattr(self.process, "process_handle")
        if self.assign_error is not None:
            raise self.assign_error

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.events.append("terminate-job")
        if self.terminate_error is not None:
            raise self.terminate_error
        if self.active_processes:
            # Windows can retain a terminated root in ActiveProcesses until the
            # launcher's process handle is closed. Descendants settle here, but
            # the retained root reference remains visible to the Job query.
            self.active_processes = 1
        if self.settle_root_on_terminate:
            self.process.returncode = -9

    def active_process_count(self) -> int:
        self.query_calls += 1
        self.events.append("query-job")
        if self.query_error is not None:
            raise self.query_error
        root_handle_open = getattr(self.process, "process_handle_open", False)
        if self.process.returncode is not None and not root_handle_open:
            return max(0, self.active_processes - 1)
        return self.active_processes

    def close(self) -> None:
        self.close_calls += 1
        self.events.append("close-job")
        if self.close_error is not None:
            raise self.close_error


def _managed_child(
    name: str,
    process: _FakeProcess,
    native_windows: bool,
) -> ManagedChild:
    if native_windows:
        return ManagedChild(
            name,
            process,
            True,
            windows_job=_FakeJob(process),
        )
    return ManagedChild(name, process, False, process_group_id=process.pid)


def _completed(
    command: Command,
    *,
    returncode: int = 0,
    stdout: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command.argv, returncode, stdout, "")


def test_dev_script_has_valid_bash_syntax() -> None:
    result = subprocess.run(
        ["bash", "-n", "scripts/dev.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_shell_entry_points_delegate_to_one_python_launcher() -> None:
    bash = DEV_SCRIPT.read_text(encoding="utf-8")
    powershell = POWERSHELL_SCRIPT.read_text(encoding="utf-8")

    assert 'exec uv run python -m app.local_dev "$@"' in bash
    assert "& uv run python -m app.local_dev @args" in powershell
    for policy_fragment in ("glmocr", "mineru", "celery", "docker compose"):
        assert policy_fragment not in bash.lower()
        assert policy_fragment not in powershell.lower()


def test_powershell_entry_point_parses_when_pwsh_is_available() -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("PowerShell is not installed on this host")
    escaped_path = str(POWERSHELL_SCRIPT).replace("'", "''")
    command = (
        "$tokens = $null; $errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped_path}', "
        "[ref]$tokens, [ref]$errors) > $null; "
        "if ($errors.Count -gt 0) { $errors | Out-String | Write-Error; exit 1 }"
    )

    result = subprocess.run(
        [pwsh, "-NoProfile", "-Command", command],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_compose_profiles_glm_and_no_longer_defines_a_worker() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")

    assert 'profiles: ["glmocr"]' in compose
    assert "  ocr:" in compose
    assert "celery_worker:" not in compose
    assert "celery_backend_venv:/workspace/backend/.venv" in compose


def test_glm_plan_uses_profile_host_addresses_and_one_boot_snapshot(
    tmp_path: Path,
) -> None:
    root = tmp_path / "Math Reader Workspace"
    preference = GlmOcrPreference(provider="glmocr")
    plan = build_launch_plan(
        preference,
        root=root,
        platform_name="linux",
        platform_release="6.8.0",
        environ={},
    )

    assert plan.stop_stale_glm is None
    assert plan.start_infrastructure.argv == (
        "docker",
        "compose",
        "--project-directory",
        str(root.resolve()),
        "--file",
        str(root.resolve() / "compose.yaml"),
        "--profile",
        "glmocr",
        "up",
        "-d",
        "--remove-orphans",
        "postgres",
        "redis",
        "ocr",
    )
    assert plan.migrate.argv[-3:] == ("run", "--rm", "migrate")
    assert plan.worker.cwd == root.resolve() / "backend"
    assert plan.frontend.cwd == root.resolve() / "frontend"
    assert plan.worker.env is not None
    assert plan.backend.env is not None
    assert (
        plan.worker.env[OCR_BOOT_PREFERENCE_ENV]
        == plan.backend.env[OCR_BOOT_PREFERENCE_ENV]
        == '{"provider":"glmocr"}'
    )
    for environment in (plan.worker.env, plan.backend.env):
        assert environment["DATABASE_URL"].endswith("@localhost:5433/math_reader")
        assert environment["REDIS_URL"] == "redis://localhost:6380/0"
        assert environment["CELERY_BROKER_URL"] == "redis://localhost:6380/0"
        assert environment["OCR_API_HOST"] == "127.0.0.1"
    assert plan.worker.env["APP_EXTRACTION_CONCURRENCY"] == "2"
    assert plan.worker.env["APP_EXTRACTION_DELAY_SECONDS"] == "15"
    assert plan.worker.env["APP_EXTRACTION_DELAY_AFTER_REQUEST"] == "5"
    assert plan.worker.env["STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS"] == "18000"
    assert plan.worker.env["STATEMENT_TASK_TIME_LIMIT_SECONDS"] == "18300"
    assert plan.worker.argv[-1] == "--concurrency=2"


def test_launcher_missing_config_serializes_one_glm_default_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "missing" / "config.json"
    captured: dict[str, object] = {}

    class _Launcher:
        def __init__(self, plan, *, interruptions) -> None:
            captured["plan"] = plan
            assert isinstance(interruptions, LauncherInterruptState)

        def run(self) -> int:
            return 0

    monkeypatch.setenv("MATH_READER_CONFIG_PATH", str(config_path))
    monkeypatch.setattr(local_dev_module, "LocalDevLauncher", _Launcher)
    monkeypatch.setattr(
        local_dev_module,
        "_install_signal_handlers",
        lambda _interruptions: {},
    )
    monkeypatch.setattr(
        local_dev_module,
        "_restore_signal_handlers",
        lambda _previous: None,
    )

    assert local_dev_module.main() == 0

    plan = captured["plan"]
    assert isinstance(plan, local_dev_module.LaunchPlan)
    assert plan.provider == "glmocr"
    assert plan.worker.env is not None
    assert plan.backend.env is not None
    assert (
        plan.worker.env[OCR_BOOT_PREFERENCE_ENV]
        == plan.backend.env[OCR_BOOT_PREFERENCE_ENV]
        == '{"provider":"glmocr"}'
    )
    assert not config_path.exists()


def test_explicit_environment_overrides_translated_worker_defaults() -> None:
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        platform_name="linux",
        environ={"APP_EXTRACTION_CONCURRENCY": "7"},
    )

    assert plan.worker.env is not None
    assert plan.worker.env["APP_EXTRACTION_CONCURRENCY"] == "7"


def test_dotenv_worker_config_wins_over_translated_defaults(
    tmp_path: Path,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / ".env").write_text(
        "APP_EXTRACTION_CONCURRENCY=9\nAPP_EXTRACTION_DELAY_SECONDS=3\n",
        encoding="utf-8",
    )

    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=root,
        platform_name="linux",
        environ={"APP_EXTRACTION_DELAY_SECONDS": "4"},
    )

    assert plan.worker.env is not None
    assert "APP_EXTRACTION_CONCURRENCY" not in plan.worker.env
    assert plan.worker.env["APP_EXTRACTION_DELAY_SECONDS"] == "4"
    assert plan.worker.env["APP_EXTRACTION_DELAY_AFTER_REQUEST"] == "5"


def test_mineru_plan_stops_stale_glm_and_starts_only_shared_infrastructure() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ={},
    )

    assert plan.stop_stale_glm is not None
    assert plan.stop_stale_glm.argv[-4:] == ("--profile", "glmocr", "stop", "ocr")
    assert plan.stop_stale_glm.argv[-2:] == ("stop", "ocr")
    assert plan.start_infrastructure.argv[-5:] == (
        "up",
        "-d",
        "--remove-orphans",
        "postgres",
        "redis",
    )
    assert "ocr" not in plan.start_infrastructure.argv[-4:]
    assert "--profile" not in plan.start_infrastructure.argv
    assert plan.worker.env is not None
    assert plan.backend.env is not None
    assert (
        plan.worker.env[OCR_BOOT_PREFERENCE_ENV]
        == plan.backend.env[OCR_BOOT_PREFERENCE_ENV]
        == '{"provider":"mineru","mineru_executable":null}'
    )


def test_native_windows_uses_solo_pool_while_wsl_uses_linux_worker() -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    windows = build_launch_plan(
        preference,
        platform_name="win32",
        platform_release="Windows",
        environ={},
    )
    wsl = build_launch_plan(
        preference,
        platform_name="linux",
        platform_release="5.15.0-microsoft-standard-WSL2",
        environ={},
    )

    assert windows.native_windows is True
    assert windows.worker.argv[-2:] == ("--pool=solo", "--concurrency=1")
    assert wsl.wsl is True
    assert "--pool=solo" not in wsl.worker.argv
    assert wsl.worker.argv[-1] == "--concurrency=2"


def test_macos_rejects_glm_before_a_plan_can_execute() -> None:
    with pytest.raises(LocalDevError, match="not supported on macOS"):
        build_launch_plan(
            GlmOcrPreference(provider="glmocr"),
            platform_name="darwin",
            environ={},
        )


def test_glm_startup_waits_for_selected_provider_before_fresh_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)
    events: list[str] = []

    monkeypatch.setattr(launcher, "_require_commands", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_execute",
        lambda command, **kwargs: (
            events.append("migration" if command == plan.migrate else "compose")
            or _completed(command)
        ),
    )
    monkeypatch.setattr(
        launcher,
        "_wait_for_infrastructure",
        lambda: events.append("infrastructure-ready"),
    )
    monkeypatch.setattr(
        launcher,
        "_wait_for_glm",
        lambda: events.append("glm-ready"),
    )

    def start_child(name: str, _command: Command) -> ManagedChild:
        events.append(name)
        process = _FakeProcess()
        process.returncode = 0
        return _managed_child(name, process, False)

    monkeypatch.setattr(launcher, "_start_child", start_child)
    monkeypatch.setattr(launcher, "_wait_for_http", lambda *args: None)

    launcher.start()

    assert events.index("infrastructure-ready") < events.index("glm-ready")
    assert events.index("glm-ready") < events.index("migration")
    assert events.index("migration") < events.index("Celery worker")


def test_glm_readiness_failure_blocks_migration_and_host_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)
    executed: list[Command] = []

    monkeypatch.setattr(launcher, "_require_commands", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_execute",
        lambda command, **kwargs: executed.append(command) or _completed(command),
    )
    monkeypatch.setattr(launcher, "_wait_for_infrastructure", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_wait_for_glm",
        lambda: (_ for _ in ()).throw(LocalDevError("GLM unavailable")),
    )
    monkeypatch.setattr(
        launcher,
        "_start_child",
        lambda *args: pytest.fail("host child started before GLM readiness"),
    )

    with pytest.raises(LocalDevError, match="GLM unavailable"):
        launcher.start()

    assert plan.migrate not in executed


def test_glm_readiness_probes_health_and_served_models_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)
    requested: list[str] = []

    class _Response:
        status = 200

        def __init__(self, payload: object) -> None:
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback) -> None:
            return None

        def read(self, _size: int = -1) -> bytes:
            return json.dumps(self.payload).encode("utf-8")

    def fake_urlopen(url: str, *, timeout: int):
        assert timeout == 5
        requested.append(url)
        if url == plan.glm_health_url:
            return _Response({"status": "ok"})
        if url == plan.glm_models_url:
            return _Response({"data": [{"id": "glm-ocr"}]})
        pytest.fail(f"unexpected GLM readiness URL: {url}")

    monkeypatch.setattr("app.local_dev.urlopen", fake_urlopen)

    assert launcher._probe_glm_once() == (True, "GLM-OCR is ready.")
    assert requested == [plan.glm_health_url, plan.glm_models_url]


def test_mineru_startup_never_calls_glm_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)
    executed: list[Command] = []

    monkeypatch.setattr(launcher, "_require_commands", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_execute",
        lambda command, **kwargs: executed.append(command) or _completed(command),
    )
    monkeypatch.setattr(launcher, "_wait_for_infrastructure", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_wait_for_glm",
        lambda: pytest.fail("MinerU startup probed GLM"),
    )

    def start_child(name: str, _command: Command) -> ManagedChild:
        process = _FakeProcess()
        process.returncode = 0
        return _managed_child(name, process, False)

    monkeypatch.setattr(launcher, "_start_child", start_child)
    monkeypatch.setattr(launcher, "_wait_for_http", lambda *args: None)

    launcher.start()

    assert executed[0] == plan.stop_stale_glm
    assert plan.migrate in executed


def test_migration_failure_propagates_exact_status_before_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)

    monkeypatch.setattr(launcher, "_require_commands", lambda: None)
    monkeypatch.setattr(launcher, "_wait_for_infrastructure", lambda: None)

    def execute(command: Command, **kwargs):
        del kwargs
        if command == plan.migrate:
            raise LaunchCommandError(command, 17)
        return _completed(command)

    monkeypatch.setattr(launcher, "_execute", execute)
    monkeypatch.setattr(
        launcher,
        "_start_child",
        lambda *args: pytest.fail("worker started after a failed migration"),
    )

    with pytest.raises(LaunchCommandError) as exc_info:
        launcher.start()

    assert exc_info.value.returncode == 17
    assert exc_info.value.command.argv[-3:] == ("run", "--rm", "migrate")


def test_launcher_main_returns_failed_migration_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ={},
    )

    class _Repository:
        def read(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

    class _FailingLauncher:
        def __init__(self, launch_plan, *, interruptions) -> None:
            assert launch_plan == plan
            assert isinstance(interruptions, LauncherInterruptState)

        def run(self) -> int:
            raise LaunchCommandError(plan.migrate, 23)

    monkeypatch.setattr(local_dev_module, "OcrConfigRepository", _Repository)
    monkeypatch.setattr(local_dev_module, "build_launch_plan", lambda preference: plan)
    monkeypatch.setattr(local_dev_module, "LocalDevLauncher", _FailingLauncher)
    monkeypatch.setattr(
        local_dev_module,
        "_install_signal_handlers",
        lambda _interruptions: {},
    )
    monkeypatch.setattr(
        local_dev_module, "_restore_signal_handlers", lambda previous: None
    )

    assert local_dev_module.main() == 23


def _launcher_plan(platform_name: str, *, timeout: float = 0.01):
    return replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name=platform_name,
            environ={},
        ),
        shutdown_timeout_seconds=timeout,
    )


def _advancing_clock():
    now = 0.0

    def monotonic() -> float:
        nonlocal now
        now += 1.0
        return now

    return monotonic


def test_signal_during_posix_spawn_is_replayed_only_after_exact_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        interruptions=interruptions,
    )
    process = _FakeProcess(pid=3100, cooperates=False)
    group_active = True

    def start_child(name: str, _command: Command) -> ManagedChild:
        interruptions.handle_signal(local_dev_module.signal.SIGTERM)
        return ManagedChild(name, process, False, process_group_id=process.pid)

    def killpg(pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        assert pgid == process.pid
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
        assert requested_signal == local_dev_module.signal.SIGTERM
        group_active = False
        process.returncode = 0

    monkeypatch.setattr(launcher, "_start_child", start_child)
    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    with pytest.raises(local_dev_module.LauncherInterrupted) as exc_info:
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert exc_info.value.exit_code == 143
    assert [child.process for child in launcher._children] == [process]
    launcher.cleanup()
    assert launcher._children == []
    assert process.wait_calls == 1


def test_spawn_registration_deferral_rejects_nesting() -> None:
    interruptions = LauncherInterruptState()

    with interruptions.defer_during_spawn_registration():
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with interruptions.defer_during_spawn_registration():
                pytest.fail("nested scope unexpectedly entered")


def test_posix_spawn_preserves_space_containing_argv_and_retains_pgid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    launcher = LocalDevLauncher(_launcher_plan("linux"))
    process = _FakeProcess(pid=3110)
    command = Command(
        ("/tool path/uv", "run", "module with spaces"),
        tmp_path / "workspace with spaces",
        {"EXAMPLE": "value with spaces"},
    )
    captured: dict[str, object] = {}

    def popen(argv, **kwargs):
        captured["argv"] = argv
        captured.update(kwargs)
        return process

    monkeypatch.setattr(local_dev_module.subprocess, "Popen", popen)

    child = launcher._start_child("worker", command)

    assert captured == {
        "argv": command.argv,
        "cwd": command.cwd,
        "env": command.env,
        "start_new_session": True,
    }
    assert child.process_group_id == process.pid


def test_windows_create_process_is_suspended_grouped_and_path_safe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}

    class _WinApi:
        def CreateProcess(self, *args):
            captured["args"] = args
            return "process-handle", "thread-handle", 3200, 3201

    command = Command(
        (r"C:\Program Files\uv.exe", "run", "module with spaces"),
        tmp_path / "workspace with spaces",
        {"EXAMPLE": "value with spaces"},
    )
    monkeypatch.setattr(local_dev_module, "_winapi_module", _WinApi())
    monkeypatch.setattr(
        local_dev_module.subprocess,
        "STARTUPINFO",
        lambda: "startup-info",
        raising=False,
    )

    process = local_dev_module._create_suspended_windows_process(command)

    args = captured["args"]
    assert args[0] is None
    assert args[1] == subprocess.list2cmdline(command.argv)
    assert args[4] is False
    assert args[5] == (
        local_dev_module._CREATE_SUSPENDED | local_dev_module._CREATE_NEW_PROCESS_GROUP
    )
    assert args[6] == command.env
    assert args[7] == str(command.cwd)
    assert args[8] == "startup-info"
    assert process.process_handle == "process-handle"


def test_windows_spawn_order_registers_before_resume_and_then_replays_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(
        _launcher_plan("win32"),
        interruptions=interruptions,
    )
    process = _FakeWindowsProcess(pid=3300, events=events)
    job = _FakeJob(process, events=events)

    def create_job() -> _FakeJob:
        events.extend(("create-job", "configure-job"))
        return job

    def create_process(_command: Command) -> _FakeWindowsProcess:
        events.append("create-suspended")
        interruptions.handle_signal(local_dev_module.signal.SIGINT)
        return process

    original_resume = process.resume_primary_thread

    def resume() -> None:
        assert launcher._children[0].process is process
        events.append("registered")
        original_resume()

    process.resume_primary_thread = resume  # type: ignore[method-assign]
    monkeypatch.setattr(local_dev_module, "_create_windows_job", create_job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        create_process,
    )

    with pytest.raises(local_dev_module.LauncherInterrupted) as exc_info:
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert exc_info.value.exit_code == 130
    assert events == [
        "create-job",
        "configure-job",
        "create-suspended",
        "assign",
        "registered",
        "resume",
        "close-thread",
    ]
    assert launcher._children[0].windows_job is job


def test_windows_job_configuration_failure_closes_created_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _Kernel32:
        def CreateJobObjectW(self, *_args):
            events.append("create-job")
            return 41

        def SetInformationJobObject(
            self,
            _handle,
            information_class,
            information_pointer,
            _information_size,
        ):
            events.append("configure-job")
            assert (
                information_class
                == local_dev_module._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION
            )
            information = local_dev_module.ctypes.cast(
                information_pointer,
                local_dev_module.ctypes.POINTER(
                    local_dev_module._JobObjectExtendedLimitInformation
                ),
            ).contents
            assert information.BasicLimitInformation.LimitFlags == (
                local_dev_module._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            return False

        def CloseHandle(self, handle):
            assert handle == 41
            events.append("close-job")
            return True

    monkeypatch.setattr(local_dev_module, "_windows_kernel32", _Kernel32)

    with pytest.raises(OSError):
        local_dev_module._create_windows_job()

    assert events == ["create-job", "configure-job", "close-job"]


def test_windows_process_creation_failure_closes_configured_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeWindowsProcess(pid=3400)
    job = _FakeJob(process, active_processes=0)
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    monkeypatch.setattr(local_dev_module, "_create_windows_job", lambda: job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        lambda _command: (_ for _ in ()).throw(OSError("create failed")),
    )

    with pytest.raises(OSError, match="create failed"):
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert job.close_calls == 1
    assert launcher._children == []


def test_windows_assignment_failure_terminates_never_run_root_and_closes_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    process = _FakeWindowsProcess(pid=3500, events=events)
    job = _FakeJob(
        process,
        active_processes=0,
        events=events,
        assign_error=OSError("assign failed"),
    )
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    monkeypatch.setattr(local_dev_module, "_create_windows_job", lambda: job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        lambda _command: process,
    )

    with pytest.raises(OSError, match="assign failed"):
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert process.terminate_calls == 1
    assert process.resume_calls == 0
    assert process.thread_close_calls == 1
    assert process.wait_calls == 1
    assert events.index("terminate-process") < events.index("wait-root")
    assert events.index("wait-root") < events.index("close-process")
    assert events.index("close-process") < events.index("query-job")
    assert events.index("query-job") < events.index("close-job")
    assert launcher._children == []


def test_windows_assignment_settlement_failure_retains_exact_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeWindowsProcess(pid=3510, cooperates=False)
    job = _FakeJob(
        process,
        active_processes=0,
        assign_error=OSError("assign failed"),
    )
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    monkeypatch.setattr(local_dev_module, "_create_windows_job", lambda: job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        lambda _command: process,
    )

    with pytest.raises(CleanupError, match="assign failed"):
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert launcher._children[0].process is process
    assert launcher._children[0].windows_job_assigned is False
    assert job.close_calls == 0
    assert process.process_close_calls == 0


def test_windows_resume_failure_settles_registered_job_before_propagating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeWindowsProcess(
        pid=3600,
        cooperates=False,
        resume_error=OSError("resume failed"),
    )
    job = _FakeJob(process)
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    monkeypatch.setattr(local_dev_module, "_create_windows_job", lambda: job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        lambda _command: process,
    )

    with pytest.raises(OSError, match="resume failed"):
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert job.terminate_calls == 1
    assert process.thread_close_calls == 1
    assert process.wait_calls == 1
    assert job.close_calls == 1
    assert process.process_close_calls == 1
    assert launcher._children == []


def test_windows_thread_close_failure_is_retried_without_reterminating_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = _FakeWindowsProcess(
        pid=3610,
        cooperates=False,
        thread_close_error=OSError("thread close failed"),
    )
    job = _FakeJob(process)
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    monkeypatch.setattr(local_dev_module, "_create_windows_job", lambda: job)
    monkeypatch.setattr(
        local_dev_module,
        "_create_suspended_windows_process",
        lambda _command: process,
    )

    with pytest.raises(CleanupError, match="thread close failed"):
        launcher._start_and_register_child("worker", launcher.plan.worker)

    assert process.resume_calls == 1
    assert process.thread_close_calls == 1
    assert job.terminate_calls == 1
    assert process.wait_calls == 1
    assert job.query_calls >= 1
    assert launcher._children[0].process is process
    assert job.close_calls == 0

    process.thread_close_error = None
    launcher.cleanup()

    assert process.signal_calls == 0
    assert job.terminate_calls == 1
    assert process.thread_close_calls == 2
    assert job.close_calls == 1
    assert process.process_close_calls == 1
    assert launcher._children == []


def test_windows_root_exit_with_job_descendants_forces_job_once_and_closes_after_zero() -> (
    None
):
    events: list[str] = []
    process = _FakeWindowsProcess(pid=3700, cooperates=False, events=events)
    process.returncode = 0
    job = _FakeJob(process, active_processes=2, events=events)
    launcher = LocalDevLauncher(
        _launcher_plan("win32"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    launcher._children.append(
        ManagedChild("frontend wrapper", process, True, windows_job=job)
    )

    launcher.cleanup()

    assert process.signal_calls == 1
    assert job.terminate_calls == 1
    assert process.wait_calls == 1
    terminate_index = events.index("terminate-job")
    verified_query_index = len(events) - 1 - events[::-1].index("query-job")
    assert terminate_index < verified_query_index
    assert events.index("close-process") < events.index("query-job")
    assert events.index("query-job") < terminate_index
    assert terminate_index < events.index("wait-root")
    assert verified_query_index < events.index("close-job")
    assert events[-1] == "close-job"
    assert launcher._children == []


def test_windows_cooperative_root_only_exit_settles_without_force_or_deadline() -> None:
    events: list[str] = []
    process = _FakeWindowsProcess(pid=3705, events=events)
    job = _FakeJob(process, events=events)
    clock_calls = 0
    sleep_calls: list[float] = []

    def bounded_clock() -> float:
        nonlocal clock_calls
        clock_calls += 1
        if clock_calls > 6:
            raise AssertionError("Windows owner exhausted its cleanup deadline")
        return clock_calls * 0.001

    launcher = LocalDevLauncher(
        _launcher_plan("win32"),
        monotonic=bounded_clock,
        sleep=sleep_calls.append,
    )
    launcher._children.append(ManagedChild("worker", process, True, windows_job=job))

    launcher.cleanup()

    assert process.signal_calls == 1
    assert process.process_close_calls == 1
    assert job.terminate_calls == 0
    assert job.close_calls == 1
    assert sleep_calls == []
    assert clock_calls <= 6
    assert events.index("close-process") < events.index("query-job")
    assert events.index("query-job") < events.index("close-job")
    assert events[-1] == "close-job"
    assert launcher._children == []


def test_windows_query_failure_is_retried_without_resending_termination() -> None:
    process = _FakeWindowsProcess(pid=3710, cooperates=False)
    job = _FakeJob(
        process,
        query_error=OSError("query failed"),
    )
    launcher = LocalDevLauncher(
        _launcher_plan("win32"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    child = ManagedChild("worker", process, True, windows_job=job)
    launcher._children.append(child)

    with pytest.raises(CleanupError, match="query failed"):
        launcher.cleanup()

    first_query_calls = job.query_calls
    assert launcher._children == [child]
    assert process.signal_calls == 1
    assert job.terminate_calls == 1
    assert job.close_calls == 0
    assert process.process_close_calls == 1

    job.query_error = None
    launcher.cleanup()

    assert process.signal_calls == 1
    assert job.terminate_calls == 1
    assert job.query_calls > first_query_calls
    assert job.close_calls == 1
    assert process.process_close_calls == 1
    assert launcher._children == []


def test_windows_job_termination_failure_is_retained_and_not_retried() -> None:
    process = _FakeWindowsProcess(pid=3720, cooperates=False)
    job = _FakeJob(
        process,
        terminate_error=OSError("job termination failed"),
    )
    launcher = LocalDevLauncher(
        _launcher_plan("win32"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    child = ManagedChild("worker", process, True, windows_job=job)
    launcher._children.append(child)

    with pytest.raises(CleanupError, match="job termination failed"):
        launcher.cleanup()

    assert process.terminate_calls == 0
    assert process.kill_calls == 0
    process.returncode = -9
    job.active_processes = 0
    launcher.cleanup()

    assert job.terminate_calls == 1
    assert launcher._children == []
    assert job.close_calls == 1


def test_windows_job_release_failure_is_retried_after_verified_settlement() -> None:
    process = _FakeWindowsProcess(pid=3730)
    job = _FakeJob(
        process,
        close_error=OSError("job close failed"),
    )
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    child = ManagedChild("worker", process, True, windows_job=job)
    launcher._children.append(child)

    with pytest.raises(CleanupError, match="job close failed"):
        launcher.cleanup()

    assert launcher._children == [child]
    assert job.close_calls == 1
    assert process.process_close_calls == 1
    assert launcher._cleanup_complete is False

    job.close_error = None
    launcher.cleanup()

    assert process.signal_calls == 1
    assert job.terminate_calls == 0
    assert job.close_calls == 2
    assert process.process_close_calls == 1
    assert launcher._children == []


def test_windows_process_handle_close_retries_before_job_verification_and_close() -> (
    None
):
    events: list[str] = []
    process = _FakeWindowsProcess(
        pid=3740,
        events=events,
        process_close_error=OSError("process close failed"),
    )
    job = _FakeJob(process, events=events)
    launcher = LocalDevLauncher(_launcher_plan("win32"))
    child = ManagedChild("worker", process, True, windows_job=job)
    launcher._children.append(child)

    with pytest.raises(CleanupError, match="process close failed"):
        launcher.cleanup()

    first_query_calls = job.query_calls
    assert first_query_calls == 0
    assert child.windows_process_handle_released is False
    assert child.windows_job_released is False
    assert process.signal_calls == 1
    assert job.terminate_calls == 0
    assert job.close_calls == 0
    assert process.process_close_calls == 1
    assert events[-1] == "close-process"
    assert launcher._children == [child]

    process.process_close_error = None
    launcher.cleanup()

    assert job.query_calls > first_query_calls
    assert job.close_calls == 1
    assert process.process_close_calls == 2
    assert process.signal_calls == 1
    assert job.terminate_calls == 0
    assert events.index("close-process") < events.index("query-job")
    verified_query_index = len(events) - 1 - events[::-1].index("query-job")
    successful_process_close_index = (
        len(events) - 1 - events[::-1].index("close-process")
    )
    assert successful_process_close_index < verified_query_index
    assert verified_query_index < events.index("close-job")
    assert launcher._children == []


def test_cleanup_continues_to_sibling_and_compose_after_owner_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    failing_process = _FakeProcess(pid=5100, cooperates=False)
    independent_process = _FakeProcess(pid=5200, cooperates=False)
    failing_child = ManagedChild(
        "failing child", failing_process, False, process_group_id=5100
    )
    launcher._children.extend(
        [
            failing_child,
            ManagedChild(
                "independent child",
                independent_process,
                False,
                process_group_id=5200,
            ),
        ]
    )
    launcher._compose_owned = True
    failing_process.returncode = 0
    active_groups = {5100, 5200}
    signals: list[tuple[int, int]] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        if requested_signal == 0:
            if pgid not in active_groups:
                raise ProcessLookupError
            return
        signals.append((pgid, requested_signal))
        if pgid != 5100:
            active_groups.discard(pgid)
        process = failing_process if pgid == 5100 else independent_process
        if pgid != 5100:
            process.returncode = (
                -9 if requested_signal == local_dev_module.signal.SIGKILL else 0
            )

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)
    compose_calls = 0

    def execute(command: Command, **kwargs):
        nonlocal compose_calls
        assert command == launcher.plan.cleanup_compose
        assert kwargs == {"check": False, "isolate_process_group": True}
        compose_calls += 1
        return _completed(command)

    monkeypatch.setattr(launcher, "_execute", execute)

    with pytest.raises(CleanupError, match="still has live members"):
        launcher.cleanup()

    first_signals = signals.copy()
    assert (5200, local_dev_module.signal.SIGTERM) in signals
    assert (5100, local_dev_module.signal.SIGKILL) in signals
    assert launcher._children == [failing_child]
    assert failing_process.wait_calls == 1
    assert independent_process.wait_calls == 1
    assert compose_calls == 1
    assert launcher._compose_owned is False
    assert launcher._cleanup_complete is False

    with pytest.raises(CleanupError, match="still has live members"):
        launcher.cleanup()

    assert signals == first_signals
    assert compose_calls == 1
    assert launcher._children == [failing_child]


def test_failed_compose_cleanup_stays_unsettled_without_reissuing_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(_launcher_plan("linux"))
    launcher._compose_owned = True
    compose_calls = 0

    def execute(command: Command, **kwargs):
        nonlocal compose_calls
        assert command == launcher.plan.cleanup_compose
        assert kwargs == {"check": False, "isolate_process_group": True}
        compose_calls += 1
        return _completed(command, returncode=8)

    monkeypatch.setattr(launcher, "_execute", execute)

    with pytest.raises(CleanupError):
        launcher.cleanup()

    assert launcher._compose_owned is True
    assert launcher._cleanup_complete is False

    with pytest.raises(CleanupError):
        launcher.cleanup()

    assert compose_calls == 1


def test_repeated_signals_during_cleanup_are_state_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        interruptions=interruptions,
    )
    process = _FakeProcess(pid=5300, cooperates=False)
    launcher._children.append(
        ManagedChild("worker", process, False, process_group_id=5300)
    )
    group_active = True

    def killpg(_pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
        assert requested_signal == local_dev_module.signal.SIGTERM
        interruptions.handle_signal(local_dev_module.signal.SIGINT)
        interruptions.handle_signal(local_dev_module.signal.SIGTERM)
        group_active = False
        process.returncode = 0

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    assert interruptions.exit_code == 130
    assert process.wait_calls == 1


def test_posix_wrapper_exit_still_terminates_and_verifies_descendant_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    process = _FakeProcess(pid=5400, cooperates=False)
    process.returncode = 0
    child = ManagedChild("worker", process, False, process_group_id=5400)
    launcher._children.append(child)
    group_active = True
    signals: list[int] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        assert pgid == 5400
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
        signals.append(requested_signal)
        if requested_signal == local_dev_module.signal.SIGKILL:
            group_active = False

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    assert signals == [
        local_dev_module.signal.SIGTERM,
        local_dev_module.signal.SIGKILL,
    ]
    assert process.wait_calls == 1
    assert launcher._children == []


def test_posix_root_only_cooperative_exit_is_reaped_without_force_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ReapAwareProcess(_FakeProcess):
        def __init__(self) -> None:
            super().__init__(pid=5405, cooperates=False)
            self.root_reaped = False

        def poll(self) -> int | None:
            returncode = super().poll()
            if returncode is not None:
                self.root_reaped = True
            return returncode

    process = _ReapAwareProcess()
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    launcher._children.append(
        ManagedChild("worker", process, False, process_group_id=5405)
    )
    signals: list[int] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        assert pgid == 5405
        if requested_signal == 0:
            if not process.root_reaped:
                return
            raise ProcessLookupError
        signals.append(requested_signal)
        assert requested_signal == local_dev_module.signal.SIGTERM
        process.returncode = 0

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    assert signals == [local_dev_module.signal.SIGTERM]
    assert process.root_reaped is True
    assert process.wait_calls == 1
    assert launcher._children == []


def test_posix_group_that_survives_force_is_retained_without_resending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        monotonic=_advancing_clock(),
        sleep=lambda _: None,
    )
    process = _FakeProcess(pid=5410, cooperates=False)
    process.returncode = 0
    child = ManagedChild("worker", process, False, process_group_id=5410)
    launcher._children.append(child)
    signals: list[int] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        assert pgid == 5410
        if requested_signal != 0:
            signals.append(requested_signal)

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    with pytest.raises(CleanupError, match="still has live members"):
        launcher.cleanup()

    assert launcher._children == [child]
    assert signals == [
        local_dev_module.signal.SIGTERM,
        local_dev_module.signal.SIGKILL,
    ]

    with pytest.raises(CleanupError):
        launcher.cleanup()

    assert signals == [
        local_dev_module.signal.SIGTERM,
        local_dev_module.signal.SIGKILL,
    ]


def test_run_returns_first_signal_status_even_when_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        interruptions=interruptions,
    )

    def start() -> None:
        interruptions.handle_signal(local_dev_module.signal.SIGTERM)

    monkeypatch.setattr(launcher, "start", start)
    monkeypatch.setattr(
        launcher,
        "cleanup",
        lambda: (_ for _ in ()).throw(CleanupError([OSError("cleanup failed")])),
    )

    assert launcher.run() == 143
    assert "cleanup failed" in capsys.readouterr().err


def test_signal_during_begin_cleanup_still_reaps_child_and_wins_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(
        _launcher_plan("linux"),
        interruptions=interruptions,
    )
    process = _FakeProcess(pid=5500, cooperates=False)
    group_active = True

    def start() -> None:
        launcher._children.append(
            ManagedChild("worker", process, False, process_group_id=5500)
        )

    def killpg(pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        assert pgid == 5500
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
        assert requested_signal == local_dev_module.signal.SIGTERM
        group_active = False
        process.returncode = 0

    begin_cleanup = interruptions.begin_cleanup
    begin_calls = 0

    def signal_during_begin_cleanup() -> None:
        nonlocal begin_calls
        begin_calls += 1
        interruptions.handle_signal(local_dev_module.signal.SIGTERM)
        begin_cleanup()

    monkeypatch.setattr(launcher, "start", start)
    monkeypatch.setattr(launcher, "wait", lambda: 0)
    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)
    monkeypatch.setattr(interruptions, "begin_cleanup", signal_during_begin_cleanup)

    assert launcher.run() == 143
    assert begin_calls == 2
    assert process.wait_calls == 1
    assert launcher._children == []


def test_launcher_main_returns_one_for_cleanup_only_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Repository:
        def read(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

    class _FailingLauncher:
        def __init__(self, _plan, *, interruptions) -> None:
            assert isinstance(interruptions, LauncherInterruptState)

        def run(self) -> int:
            raise CleanupError([OSError("cleanup failed")])

    monkeypatch.setattr(local_dev_module, "OcrConfigRepository", _Repository)
    monkeypatch.setattr(local_dev_module, "LocalDevLauncher", _FailingLauncher)
    monkeypatch.setattr(
        local_dev_module,
        "_install_signal_handlers",
        lambda _interruptions: {},
    )
    monkeypatch.setattr(
        local_dev_module,
        "_restore_signal_handlers",
        lambda _previous: None,
    )

    assert local_dev_module.main() == 1


def test_launcher_does_not_search_broadly_for_stale_processes() -> None:
    source = (REPO_ROOT / "backend" / "app" / "local_dev.py").read_text(
        encoding="utf-8"
    )

    for forbidden in (
        "pgrep",
        "pkill",
        "killall",
        "taskkill",
        "tasklist",
        "lsof",
    ):
        assert forbidden not in source


def test_readme_documents_cross_platform_local_startup_contract() -> None:
    readme = README.read_text(encoding="utf-8")
    frontend_readme = FRONTEND_README.read_text(encoding="utf-8")
    ocr_architecture = OCR_ARCHITECTURE.read_text(encoding="utf-8")
    normalized = " ".join(readme.split())
    normalized_ocr_architecture = " ".join(ocr_architecture.split())

    assert "./scripts/dev.sh" in readme
    assert r".\scripts\dev.ps1" in readme
    assert "wsl --distribution Ubuntu" in readme
    assert "Native Windows" in normalized
    assert "best-effort" in normalized
    assert "macOS" in readme
    assert "--profile glmocr" in readme
    assert "--remove-orphans" in readme
    assert "docker compose run --rm migrate" in readme
    assert "host-owned" in normalized
    assert "Settings → OCR service" in readme
    assert "entire launcher is stopped and started again" in normalized
    assert "command -v mineru" in readme
    assert "Get-Command mineru" in readme
    assert "${XDG_CONFIG_HOME:-$HOME/.config}/math_reader/config.json" in readme
    assert "$HOME/Library/Application Support/Math Reader/config.json" in readme
    assert 'Join-Path $env:APPDATA "Math Reader\\config.json"' in readme
    assert "same WSL distribution" in normalized
    assert "Manual OCR smoke checks" in readme
    assert "MATH_READER_OCR_BOOT_PREFERENCE" in readme
    assert "MATH_READER_OCR_BOOT_PREFERENCE" in frontend_readme
    assert "Supported local startup uses that launcher" in normalized_ocr_architecture
    assert "both commands must explicitly receive the same serialized" in (
        normalized_ocr_architecture
    )
    assert "Neither process rereads the OS-native preference repository" in (
        normalized_ocr_architecture
    )
    assert "development fallback" not in normalized_ocr_architecture
    direct_backend_command = "uv run uvicorn app.main:app --reload --port 8000"
    assert direct_backend_command not in readme
    assert direct_backend_command not in frontend_readme
