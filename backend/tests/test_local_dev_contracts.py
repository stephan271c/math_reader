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


def _managed_child(
    name: str,
    process: _FakeProcess,
    native_windows: bool,
) -> ManagedChild:
    return ManagedChild(name, process, native_windows)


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


def test_windows_force_escalation_waits_for_async_owned_root_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="win32",
            environ={},
        ),
        shutdown_timeout_seconds=0.1,
    )
    root_pid = 4100
    process = _FakeProcess(
        pid=root_pid,
        cooperates=False,
        exit_on_wait=-9,
    )
    launcher = LocalDevLauncher(plan)
    launcher._children.append(ManagedChild("frontend wrapper", process, True))
    calls: list[tuple[str, ...]] = []

    def taskkill(argv, **kwargs):
        assert kwargs == {
            "check": False,
            "capture_output": True,
            "text": True,
            "creationflags": 0x00000200,
        }
        assert tuple(argv) == ("taskkill", "/PID", "4100", "/T", "/F")
        calls.append(tuple(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(local_dev_module.subprocess, "run", taskkill)

    launcher.cleanup()

    assert calls == [("taskkill", "/PID", "4100", "/T", "/F")]
    assert process.returncode == -9
    assert process.wait_calls == 1
    assert process.kill_calls == 0


def test_windows_force_escalation_falls_back_when_taskkill_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="win32",
            environ={},
        ),
        shutdown_timeout_seconds=0.01,
    )
    process = _FakeProcess(pid=4101, cooperates=False)
    launcher = LocalDevLauncher(plan, sleep=lambda _: None)
    launcher._children.append(ManagedChild("worker", process, True))
    monkeypatch.setattr(
        local_dev_module.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, "", "failed"),
    )

    launcher.cleanup()

    assert process.kill_calls == 1
    assert process.wait_calls == 1


def test_cleanup_errors_when_force_killed_direct_child_does_not_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="win32",
            environ={},
        ),
        shutdown_timeout_seconds=0.01,
    )
    process = _FakeProcess(pid=4200, cooperates=False)
    launcher = LocalDevLauncher(plan, sleep=lambda _: None)
    launcher._children.append(ManagedChild("worker", process, True))
    monkeypatch.setattr(
        local_dev_module.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "", ""),
    )

    with pytest.raises(CleanupError, match="did not stop and reap"):
        launcher.cleanup()

    assert launcher._children == [ManagedChild("worker", process, True, True)]
    assert launcher._cleanup_complete is False


def test_cleanup_continues_to_other_children_and_compose_after_one_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="linux",
            environ={},
        ),
        shutdown_timeout_seconds=0.01,
    )
    now = 0.0

    def monotonic() -> float:
        nonlocal now
        now += 1.0
        return now

    launcher = LocalDevLauncher(plan, monotonic=monotonic, sleep=lambda _: None)
    failing_process = _FakeProcess(pid=5100, cooperates=False)
    independent_process = _FakeProcess(pid=5200, cooperates=False)
    launcher._children.extend(
        [
            ManagedChild("failing child", failing_process, False),
            ManagedChild("independent child", independent_process, False),
        ]
    )
    launcher._compose_owned = True
    signals: list[tuple[int, int]] = []

    def killpg(pid: int, requested_signal: int) -> None:
        signals.append((pid, requested_signal))
        if (
            pid == failing_process.pid
            and requested_signal == local_dev_module.signal.SIGTERM
        ):
            raise PermissionError("simulated signal failure")
        process = failing_process if pid == failing_process.pid else independent_process
        process.returncode = (
            -9 if requested_signal == local_dev_module.signal.SIGKILL else 0
        )

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)
    compose_calls = 0

    def execute(command: Command, **kwargs):
        nonlocal compose_calls
        assert command == plan.cleanup_compose
        assert kwargs == {"check": False, "isolate_process_group": True}
        compose_calls += 1
        return _completed(command)

    monkeypatch.setattr(launcher, "_execute", execute)

    with pytest.raises(CleanupError) as exc_info:
        launcher.cleanup()

    assert len(exc_info.value.errors) == 1
    assert isinstance(exc_info.value.errors[0], PermissionError)
    assert (independent_process.pid, local_dev_module.signal.SIGTERM) in signals
    assert (failing_process.pid, local_dev_module.signal.SIGKILL) in signals
    assert failing_process.wait_calls == 1
    assert independent_process.wait_calls == 1
    assert compose_calls == 1
    assert launcher._compose_owned is False
    assert launcher._cleanup_complete is True

    launcher.cleanup()
    assert compose_calls == 1


def test_repeated_signals_do_not_interrupt_ordinary_cleanup() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="win32",
        environ={},
    )
    interruptions = LauncherInterruptState()

    class _SignalDuringCleanupProcess(_FakeProcess):
        def terminate(self) -> None:
            super().terminate()
            interruptions.handle_signal(local_dev_module.signal.SIGINT)
            interruptions.handle_signal(local_dev_module.signal.SIGTERM)

    process = _SignalDuringCleanupProcess()
    launcher = LocalDevLauncher(plan, interruptions=interruptions)
    launcher._children.append(ManagedChild("worker", process, True))
    launcher.cleanup()

    assert interruptions.exit_code == 130
    assert process.terminate_calls == 1
    assert process.wait_calls == 1


def test_posix_cleanup_signals_the_exact_owned_process_group_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ={},
    )
    launcher = LocalDevLauncher(plan)
    process = _FakeProcess(pid=24680, cooperates=False)
    launcher._children.append(ManagedChild("worker", process, False))
    signals: list[tuple[int, int]] = []

    def fake_killpg(pid: int, requested_signal: int) -> None:
        signals.append((pid, requested_signal))
        process.returncode = 0

    monkeypatch.setattr(local_dev_module.os, "killpg", fake_killpg)

    launcher.cleanup()

    assert signals == [(24680, local_dev_module.signal.SIGTERM)]
    assert process.wait_calls == 1


def test_posix_cleanup_force_kills_a_stubborn_direct_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="linux",
            environ={},
        ),
        shutdown_timeout_seconds=0.01,
    )
    now = 0.0

    def monotonic() -> float:
        nonlocal now
        now += 1.0
        return now

    launcher = LocalDevLauncher(plan, monotonic=monotonic, sleep=lambda _: None)
    process = _FakeProcess(pid=24681, cooperates=False, exit_on_wait=-9)
    launcher._children.append(ManagedChild("worker", process, False))
    signals: list[tuple[int, int]] = []

    def fake_killpg(pid: int, requested_signal: int) -> None:
        assert pid == process.pid
        signals.append((pid, requested_signal))

    monkeypatch.setattr(local_dev_module.os, "killpg", fake_killpg)

    launcher.cleanup()

    assert process.poll() == -9
    assert signals == [
        (process.pid, local_dev_module.signal.SIGTERM),
        (process.pid, local_dev_module.signal.SIGKILL),
    ]
    assert process.wait_calls == 1


def test_launcher_does_not_search_broadly_for_stale_processes() -> None:
    source = (REPO_ROOT / "backend" / "app" / "local_dev.py").read_text(
        encoding="utf-8"
    )

    for forbidden in ("pgrep", "pkill", "killall", "tasklist", "lsof"):
        assert forbidden not in source


def test_readme_documents_cross_platform_local_startup_contract() -> None:
    readme = README.read_text(encoding="utf-8")
    normalized = " ".join(readme.split())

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
