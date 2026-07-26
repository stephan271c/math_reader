from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import platform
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
COMPOSE_FILE = REPO_ROOT / "compose.yaml"
README = REPO_ROOT / "README.md"
FRONTEND_README = REPO_ROOT / "frontend" / "README.md"
OCR_ARCHITECTURE = REPO_ROOT / "OCR_refactor.md"


class _FakeProcess:
    def __init__(
        self,
        *,
        pid: int = 12345,
        returncode: int | None = None,
    ) -> None:
        self.pid = pid
        self.returncode = returncode
        self.wait_calls = 0
        self.wait_timeouts: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        self.wait_timeouts.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired(("fake-process",), timeout)
        return self.returncode


def _managed_child(name: str, process: _FakeProcess) -> ManagedChild:
    return ManagedChild(  # type: ignore[arg-type]
        name,
        process,
        process.pid,
    )


def _completed(
    command: Command,
    *,
    returncode: int = 0,
    stdout: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command.argv, returncode, stdout, "")


def _launcher_plan(*, timeout: float = 0.01):
    return replace(
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            platform_name="linux",
            environ={},
        ),
        shutdown_timeout_seconds=timeout,
    )


def _advancing_clock(step: float = 1.0):
    now = 0.0

    def monotonic() -> float:
        nonlocal now
        now += step
        return now

    return monotonic


def test_dev_script_has_valid_bash_syntax_and_is_a_thin_delegate() -> None:
    result = subprocess.run(
        ["bash", "-n", "scripts/dev.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    script = DEV_SCRIPT.read_text(encoding="utf-8")

    assert result.returncode == 0, result.stderr
    assert 'exec uv run python -m app.local_dev "$@"' in script
    for policy_fragment in ("glmocr", "mineru", "celery", "docker compose"):
        assert policy_fragment not in script.lower()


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
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=root,
        platform_name="linux",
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
        local_dev_module, "_install_signal_handlers", lambda _interruptions: {}
    )
    monkeypatch.setattr(
        local_dev_module, "_restore_signal_handlers", lambda _previous: None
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


@pytest.mark.parametrize(
    ("configured_value", "expected"),
    [
        (None, False),
        ("0", False),
        ("false", False),
        ("", False),
        ("unexpected", False),
        ("1", True),
        (" true ", True),
        ("YES", True),
    ],
)
def test_launch_plan_parses_dev_keep_compose(
    configured_value: str | None,
    expected: bool,
) -> None:
    environ = {} if configured_value is None else {"DEV_KEEP_COMPOSE": configured_value}

    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name="linux",
        environ=environ,
    )

    assert plan.keep_compose is expected


@pytest.mark.parametrize("platform_name", ["linux", "darwin"])
def test_supported_platforms_build_the_same_posix_worker_plan(
    platform_name: str,
) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        platform_name=platform_name,
        environ={},
    )

    assert "--pool=solo" not in plan.worker.argv
    assert plan.worker.argv[-1] == "--concurrency=2"


def test_microsoft_linux_release_does_not_change_the_linux_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    expected = build_launch_plan(preference, platform_name="linux", environ={})
    monkeypatch.setattr(
        platform,
        "release",
        lambda: "5.15.0-microsoft-standard-WSL2",
    )

    assert build_launch_plan(preference, platform_name="linux", environ={}) == expected


@pytest.mark.parametrize("platform_name", ["win32", "cygwin_nt-10.0"])
def test_unsupported_platforms_fail_before_building_commands(
    platform_name: str,
    tmp_path: Path,
) -> None:
    root = tmp_path / "must not resolve"

    with pytest.raises(LocalDevError, match="WSL2"):
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            root=root,
            platform_name=platform_name,
            environ={},
        )


def test_launcher_main_rejects_unsupported_platform_before_reading_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _UnexpectedRepository:
        def __init__(self) -> None:
            pytest.fail("unsupported launcher read OCR configuration")

    monkeypatch.setattr(local_dev_module.sys, "platform", "win32")
    monkeypatch.setattr(local_dev_module, "OcrConfigRepository", _UnexpectedRepository)
    monkeypatch.setattr(
        local_dev_module, "_install_signal_handlers", lambda _interruptions: {}
    )
    monkeypatch.setattr(
        local_dev_module, "_restore_signal_handlers", lambda _previous: None
    )

    assert local_dev_module.main() == 1
    assert "WSL2" in capsys.readouterr().err


def test_macos_rejects_glm_before_a_plan_can_execute() -> None:
    with pytest.raises(LocalDevError, match="not supported on macOS"):
        build_launch_plan(
            GlmOcrPreference(provider="glmocr"),
            platform_name="darwin",
            environ={},
        )


def test_glm_startup_makes_web_app_ready_before_starting_provider_worker(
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
        "_probe_glm_once",
        lambda: events.append("glm-ready") or (True, "ready"),
    )

    def start_child(name: str, _command: Command) -> ManagedChild:
        events.append(name)
        return _managed_child(name, _FakeProcess(returncode=0))

    monkeypatch.setattr(launcher, "_start_child", start_child)
    monkeypatch.setattr(launcher, "_wait_for_http", lambda *args: None)

    launcher.start()

    assert events.index("infrastructure-ready") < events.index("migration")
    assert events.index("migration") < events.index("backend")
    assert events.index("migration") < events.index("frontend")
    assert "glm-ready" not in events
    assert "Celery worker" not in events

    launcher._advance_glm_startup()

    assert events.index("backend") < events.index("glm-ready")
    assert events.index("frontend") < events.index("glm-ready")
    assert events.index("glm-ready") < events.index("Celery worker")


def test_glm_readiness_timeout_leaves_web_app_running_and_keeps_polling(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = replace(
        build_launch_plan(
            GlmOcrPreference(provider="glmocr"),
            platform_name="linux",
            environ={},
        ),
        glm_timeout_seconds=1.0,
        glm_poll_interval_seconds=0.25,
    )
    now = 0.0
    launcher = LocalDevLauncher(plan, monotonic=lambda: now)
    executed: list[Command] = []
    started: list[str] = []

    monkeypatch.setattr(launcher, "_require_commands", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_execute",
        lambda command, **kwargs: executed.append(command) or _completed(command),
    )
    monkeypatch.setattr(launcher, "_wait_for_infrastructure", lambda: None)
    monkeypatch.setattr(
        launcher,
        "_start_child",
        lambda name, _command: (
            started.append(name) or _managed_child(name, _FakeProcess(returncode=None))
        ),
    )
    monkeypatch.setattr(launcher, "_wait_for_http", lambda *args: None)
    monkeypatch.setattr(
        launcher,
        "_probe_glm_once",
        lambda: (False, "connection refused"),
    )

    launcher.start()
    launcher._advance_glm_startup()
    now = 2.0
    launcher._advance_glm_startup()

    assert plan.migrate in executed
    assert started == ["backend", "frontend"]
    assert launcher._glm_startup_deadline is not None
    output = capsys.readouterr().out
    assert "web application remains available" in output
    assert "keep checking" in output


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

    monkeypatch.setattr(local_dev_module, "urlopen", fake_urlopen)

    assert launcher._probe_glm_once() == (True, "GLM-OCR is ready.")
    assert requested == [plan.glm_health_url, plan.glm_models_url]


def test_mineru_startup_never_calls_glm_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _launcher_plan()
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
        "_probe_glm_once",
        lambda: pytest.fail("MinerU startup probed GLM"),
    )
    monkeypatch.setattr(
        launcher,
        "_start_child",
        lambda name, _command: _managed_child(name, _FakeProcess(returncode=0)),
    )
    monkeypatch.setattr(launcher, "_wait_for_http", lambda *args: None)

    launcher.start()

    assert executed[0] == plan.stop_stale_glm
    assert plan.migrate in executed


def test_migration_failure_propagates_exact_status_before_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _launcher_plan()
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


def test_launcher_main_returns_failed_migration_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _launcher_plan()

    class _Repository:
        def read(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

    class _FailingLauncher:
        def __init__(self, launch_plan, *, interruptions) -> None:
            assert launch_plan == plan

        def run(self) -> int:
            raise LaunchCommandError(plan.migrate, 23)

    monkeypatch.setattr(local_dev_module, "OcrConfigRepository", _Repository)
    monkeypatch.setattr(local_dev_module, "build_launch_plan", lambda preference: plan)
    monkeypatch.setattr(local_dev_module, "LocalDevLauncher", _FailingLauncher)
    monkeypatch.setattr(
        local_dev_module, "_install_signal_handlers", lambda _interruptions: {}
    )
    monkeypatch.setattr(
        local_dev_module, "_restore_signal_handlers", lambda _previous: None
    )

    assert local_dev_module.main() == 23


def test_signal_during_spawn_is_replayed_only_after_exact_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(_launcher_plan(), interruptions=interruptions)
    process = _FakeProcess(pid=3100)
    group_active = True

    def start_child(name: str, _command: Command) -> ManagedChild:
        interruptions.handle_signal(local_dev_module.signal.SIGTERM)
        return _managed_child(name, process)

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
    assert process.wait_calls == 1


def test_spawn_registration_deferral_rejects_nesting() -> None:
    interruptions = LauncherInterruptState()

    with interruptions.defer_during_spawn_registration():
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with interruptions.defer_during_spawn_registration():
                pytest.fail("nested scope unexpectedly entered")


@pytest.mark.parametrize("child_name", ["worker", "backend", "frontend"])
def test_every_child_spawn_is_session_isolated_and_path_safe(
    child_name: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    launcher = LocalDevLauncher(_launcher_plan())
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

    child = launcher._start_child(child_name, command)

    assert captured == {
        "argv": command.argv,
        "cwd": command.cwd,
        "env": command.env,
        "start_new_session": True,
    }
    assert child.process_group_id == process.pid


def test_cleanup_sends_term_to_every_group_before_waiting_and_reaps_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan(), monotonic=_advancing_clock(), sleep=lambda _: None
    )
    processes = [_FakeProcess(pid=4100 + index) for index in range(3)]
    launcher._children.extend(
        _managed_child(name, process)
        for name, process in zip(("worker", "backend", "frontend"), processes)
    )
    active_groups = {process.pid for process in processes}
    events: list[tuple[str, int, int]] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        events.append(
            ("signal" if requested_signal else "probe", pgid, requested_signal)
        )
        if requested_signal == 0:
            if pgid not in active_groups:
                raise ProcessLookupError
            return
        if requested_signal == local_dev_module.signal.SIGKILL:
            active_groups.discard(pgid)
            next(
                process for process in processes if process.pid == pgid
            ).returncode = -9

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    first_probe = next(
        index for index, event in enumerate(events) if event[0] == "probe"
    )
    term_events = [
        event
        for event in events[:first_probe]
        if event[2] == local_dev_module.signal.SIGTERM
    ]
    assert {event[1] for event in term_events} == {process.pid for process in processes}
    assert all(process.wait_calls == 1 for process in processes)


def test_cleanup_reaping_shares_one_deadline_and_verifies_every_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan(timeout=2.0),
        monotonic=_advancing_clock(step=0.25),
        sleep=lambda _: None,
    )
    first = _FakeProcess(pid=4150, returncode=0)
    second = _FakeProcess(pid=4160, returncode=0)
    launcher._children.extend(
        [_managed_child("first", first), _managed_child("second", second)]
    )
    active_groups = {first.pid, second.pid}
    probe_counts = {first.pid: 0, second.pid: 0}

    def killpg(pgid: int, requested_signal: int) -> None:
        if requested_signal == 0:
            probe_counts[pgid] += 1
            if pgid not in active_groups:
                raise ProcessLookupError
            return
        assert requested_signal == local_dev_module.signal.SIGTERM
        active_groups.discard(pgid)

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    assert first.wait_timeouts == [1.5]
    assert second.wait_timeouts == [1.75]
    assert probe_counts == {first.pid: 3, second.pid: 3}


def test_wrapper_exit_still_terminates_and_kills_live_descendant_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan(), monotonic=_advancing_clock(), sleep=lambda _: None
    )
    process = _FakeProcess(pid=4200, returncode=0)
    launcher._children.append(_managed_child("worker wrapper", process))
    group_active = True
    signals: list[int] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        assert pgid == process.pid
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


def test_cooperative_group_receives_only_term_and_is_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(_launcher_plan())
    process = _FakeProcess(pid=4300)
    launcher._children.append(_managed_child("worker", process))
    group_active = True
    signals: list[int] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        assert pgid == process.pid
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
        signals.append(requested_signal)
        assert requested_signal == local_dev_module.signal.SIGTERM
        group_active = False
        process.returncode = 0

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    launcher.cleanup()

    assert signals == [local_dev_module.signal.SIGTERM]
    assert process.wait_calls == 1


def test_force_escalation_occurs_once_when_group_remains_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan(), monotonic=_advancing_clock(), sleep=lambda _: None
    )
    process = _FakeProcess(pid=4400, returncode=0)
    launcher._children.append(_managed_child("worker", process))
    signals: list[int] = []

    def killpg(_pgid: int, requested_signal: int) -> None:
        if requested_signal != 0:
            signals.append(requested_signal)

    monkeypatch.setattr(local_dev_module.os, "killpg", killpg)

    with pytest.raises(CleanupError, match="still has live members"):
        launcher.cleanup()

    assert signals == [
        local_dev_module.signal.SIGTERM,
        local_dev_module.signal.SIGKILL,
    ]
    assert process.wait_calls == 1


def test_cleanup_continues_to_sibling_and_compose_after_group_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(
        _launcher_plan(), monotonic=_advancing_clock(), sleep=lambda _: None
    )
    failing_process = _FakeProcess(pid=5100, returncode=0)
    sibling_process = _FakeProcess(pid=5200)
    launcher._children.extend(
        [
            _managed_child("failing child", failing_process),
            _managed_child("independent child", sibling_process),
        ]
    )
    launcher._compose_owned = True
    active_groups = {5100, 5200}
    signals: list[tuple[int, int]] = []

    def killpg(pgid: int, requested_signal: int) -> None:
        if requested_signal == 0:
            if pgid not in active_groups:
                raise ProcessLookupError
            return
        signals.append((pgid, requested_signal))
        if pgid == 5200:
            active_groups.discard(pgid)
            sibling_process.returncode = 0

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

    assert (5200, local_dev_module.signal.SIGTERM) in signals
    assert (5100, local_dev_module.signal.SIGKILL) in signals
    assert failing_process.wait_calls == 1
    assert sibling_process.wait_calls == 1
    assert compose_calls == 1


@pytest.mark.parametrize(
    ("keep_compose", "expected_cleanup_calls"),
    [(False, 1), (True, 0)],
)
def test_cleanup_skips_owned_compose_only_when_configured(
    keep_compose: bool,
    expected_cleanup_calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(replace(_launcher_plan(), keep_compose=keep_compose))
    launcher._compose_owned = True
    cleanup_calls: list[Command] = []

    def execute(command: Command, **kwargs):
        assert kwargs == {"check": False, "isolate_process_group": True}
        cleanup_calls.append(command)
        return _completed(command)

    monkeypatch.setattr(launcher, "_execute", execute)

    launcher.cleanup()

    assert cleanup_calls == [launcher.plan.cleanup_compose] * expected_cleanup_calls
    assert launcher._compose_owned is False


def test_failed_compose_cleanup_is_reported_after_child_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = LocalDevLauncher(_launcher_plan())
    launcher._compose_owned = True
    monkeypatch.setattr(
        launcher,
        "_execute",
        lambda command, **kwargs: _completed(command, returncode=8),
    )

    with pytest.raises(CleanupError) as exc_info:
        launcher.cleanup()

    assert any(
        isinstance(error, LaunchCommandError) and error.returncode == 8
        for error in exc_info.value.errors
    )


def test_repeated_signals_during_cleanup_are_state_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(_launcher_plan(), interruptions=interruptions)
    process = _FakeProcess(pid=5300)
    launcher._children.append(_managed_child("worker", process))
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


def test_run_returns_first_signal_status_even_when_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interruptions = LauncherInterruptState()
    launcher = LocalDevLauncher(_launcher_plan(), interruptions=interruptions)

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
    launcher = LocalDevLauncher(_launcher_plan(), interruptions=interruptions)
    process = _FakeProcess(pid=5500)
    group_active = True

    def start() -> None:
        launcher._children.append(_managed_child("worker", process))

    def killpg(_pgid: int, requested_signal: int) -> None:
        nonlocal group_active
        if requested_signal == 0:
            if not group_active:
                raise ProcessLookupError
            return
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


def test_launcher_main_returns_one_for_cleanup_only_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Repository:
        def read(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

    class _FailingLauncher:
        def __init__(self, _plan, *, interruptions) -> None:
            pass

        def run(self) -> int:
            raise CleanupError([OSError("cleanup failed")])

    monkeypatch.setattr(local_dev_module, "OcrConfigRepository", _Repository)
    monkeypatch.setattr(local_dev_module, "LocalDevLauncher", _FailingLauncher)
    monkeypatch.setattr(
        local_dev_module, "_install_signal_handlers", lambda _interruptions: {}
    )
    monkeypatch.setattr(
        local_dev_module, "_restore_signal_handlers", lambda _previous: None
    )

    assert local_dev_module.main() == 1


def test_launcher_does_not_search_broadly_for_stale_processes() -> None:
    source = (REPO_ROOT / "backend" / "app" / "local_dev.py").read_text(
        encoding="utf-8"
    )

    for forbidden in ("pgrep", "pkill", "killall", "lsof"):
        assert forbidden not in source


def test_documentation_describes_the_supported_local_startup_contract() -> None:
    readme = README.read_text(encoding="utf-8")
    frontend_readme = FRONTEND_README.read_text(encoding="utf-8")
    ocr_architecture = OCR_ARCHITECTURE.read_text(encoding="utf-8")
    normalized = " ".join(readme.split())
    normalized_ocr_architecture = " ".join(ocr_architecture.split())

    assert "./scripts/dev.sh" in readme
    assert "Linux, macOS, and WSL2" in normalized
    assert "native windows and cygwin are unsupported" in normalized.lower()
    assert "same WSL distribution" in normalized
    assert "--profile glmocr" in readme
    assert "--remove-orphans" in readme
    assert "docker compose run --rm migrate" in readme
    assert "host-owned" in normalized
    assert "Settings → OCR service" in readme
    assert "entire launcher is stopped and started again" in normalized
    assert "MATH_READER_OCR_BOOT_PREFERENCE" in readme
    assert "MATH_READER_OCR_BOOT_PREFERENCE" in frontend_readme
    assert "Supported local startup uses that launcher" in normalized_ocr_architecture
    assert "both commands must explicitly receive the same serialized" in (
        normalized_ocr_architecture
    )
    assert "Neither process rereads the POSIX preference repository" in (
        normalized_ocr_architecture
    )
    direct_backend_command = "uv run uvicorn app.main:app --reload --port 8000"
    assert direct_backend_command not in readme
    assert direct_backend_command not in frontend_readme
