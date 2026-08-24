from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
import platform
import signal
import subprocess
import sys
from typing import Any
from urllib.error import URLError

import pytest

import app.local_dev as local_dev_module
from app.local_dev import (
    CleanupError,
    Command,
    LaunchCommandError,
    LauncherInterruptState,
    LauncherRuntimePorts,
    LocalDevError,
    LocalDevLauncher,
    ManagedChild,
    SystemLauncherExecutor,
    SystemLauncherClock,
    SystemLauncherProcessPort,
    UrlLauncherReadinessPort,
    build_launch_plan,
    compose_system_local_dev_launcher,
    resolve_launch_environment,
    resolve_vector_embedding_device,
)
from app.settings.application_preferences import (
    DEFAULT_VECTOR_EMBEDDING_PREFERENCE,
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
    VectorEmbeddingPreference,
)
from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_SCRIPT = REPO_ROOT / "scripts" / "dev.sh"
COMPOSE_FILE = REPO_ROOT / "compose.yaml"
README = REPO_ROOT / "README.md"
FRONTEND_README = REPO_ROOT / "frontend" / "README.md"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_vector_embedding_device_honors_cpu_and_available_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert (
        resolve_vector_embedding_device(VectorEmbeddingPreference(device="cpu"))
        == "cpu"
    )
    assert (
        resolve_vector_embedding_device(VectorEmbeddingPreference(device="gpu"))
        == "cuda"
    )


class FakeExecutor:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self.events = events
        self.required: tuple[str, ...] | None = None
        self.failures: dict[Command, int] = {}
        self.results: dict[Command, subprocess.CompletedProcess[str]] = {}

    def require_commands(self, commands: tuple[str, ...]) -> None:
        self.required = commands
        self.events.append(("require", *commands))

    def execute(
        self,
        command: Command,
        *,
        check: bool = True,
        capture_output: bool = False,
        isolate_process_group: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        self.events.append(
            ("execute", command, check, capture_output, isolate_process_group)
        )
        returncode = self._lookup(self.failures, command, 0)
        result = self._lookup(
            self.results,
            command,
            subprocess.CompletedProcess(command.argv, returncode, "", ""),
        )
        if check and result.returncode != 0:
            raise LaunchCommandError(command, result.returncode)
        return result

    @staticmethod
    def _lookup(mapping, command: Command, default):
        try:
            return mapping.get(command, default)
        except TypeError:
            return next(
                (value for candidate, value in mapping.items() if candidate == command),
                default,
            )


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid


class FakeProcesses:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self.events = events
        self.children: list[ManagedChild] = []
        self.returncodes: dict[int, int | None] = {}
        self.alive: set[int] = set()
        self.uncooperative: set[str] = set()
        self.termination_errors: set[str] = set()
        self.on_start = None

    def start(self, name: str, command: Command) -> ManagedChild:
        child = ManagedChild(  # type: ignore[arg-type]
            name,
            FakeProcess(4000 + len(self.children)),
            4000 + len(self.children),
        )
        self.children.append(child)
        self.returncodes[child.process_group_id] = None
        self.alive.add(child.process_group_id)
        self.events.append(("start", name, command))
        if self.on_start is not None:
            self.on_start(name)
        return child

    def poll(self, child: ManagedChild) -> int | None:
        return self.returncodes[child.process_group_id]

    def group_is_alive(self, child: ManagedChild) -> bool:
        return child.process_group_id in self.alive

    def request_termination(self, child: ManagedChild) -> None:
        self.events.append(("terminate", child.name))
        if child.name in self.termination_errors:
            raise OSError(f"cannot terminate {child.name}")
        if child.name not in self.uncooperative:
            self.alive.discard(child.process_group_id)
            self.returncodes[child.process_group_id] = 0

    def force_kill(self, child: ManagedChild) -> None:
        self.events.append(("kill", child.name))
        self.alive.discard(child.process_group_id)
        self.returncodes[child.process_group_id] = -signal.SIGKILL

    def wait(self, child: ManagedChild, timeout: float) -> None:
        self.events.append(("wait", child.name, timeout))
        if self.returncodes[child.process_group_id] is None:
            raise subprocess.TimeoutExpired((child.name,), timeout)


class FakeReadiness:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self.events = events
        self.statuses: dict[str, deque[int | Exception]] = defaultdict(deque)
        self.payloads: dict[str, object] = {}

    def status(self, url: str, *, timeout: float) -> int:
        self.events.append(("status", url, timeout))
        outcome: int | Exception = (
            self.statuses[url].popleft() if self.statuses[url] else 200
        )
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def json(self, url: str, *, timeout: float) -> object:
        self.events.append(("json", url, timeout))
        return self.payloads.get(url, {"data": []})


@dataclass
class LauncherScenario:
    launcher: LocalDevLauncher
    plan: local_dev_module.LaunchPlan
    events: list[tuple[Any, ...]]
    executor: FakeExecutor
    processes: FakeProcesses
    readiness: FakeReadiness
    clock: FakeClock


def launcher_scenario(
    *,
    provider: str = "mineru",
    keep_compose: bool = False,
    reload_enabled: bool = True,
    shutdown_timeout: float = 0.1,
    interruptions: LauncherInterruptState | None = None,
) -> LauncherScenario:
    preference = (
        GlmOcrPreference(provider="glmocr")
        if provider == "glmocr"
        else MineruOcrPreference(provider="mineru", mineru_executable=None)
    )
    plan = replace(
        build_launch_plan(
            preference,
            root=REPO_ROOT,
            platform_name="linux",
            environ={},
            vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
            embedding_device="cpu",
            reload_enabled=reload_enabled,
        ),
        keep_compose=keep_compose,
        infrastructure_timeout_seconds=2.0,
        glm_timeout_seconds=1.0,
        glm_poll_interval_seconds=0.25,
        backend_timeout_seconds=2.0,
        frontend_timeout_seconds=2.0,
        shutdown_timeout_seconds=shutdown_timeout,
    )
    events: list[tuple[Any, ...]] = []
    executor = FakeExecutor(events)
    executor.results[plan.postgres_ready] = subprocess.CompletedProcess(
        plan.postgres_ready.argv, 0, "accepting connections\n", ""
    )
    executor.results[plan.redis_ready] = subprocess.CompletedProcess(
        plan.redis_ready.argv, 0, "PONG\n", ""
    )
    processes = FakeProcesses(events)
    readiness = FakeReadiness(events)
    clock = FakeClock()
    launcher = LocalDevLauncher(
        plan,
        runtime_ports=LauncherRuntimePorts(
            executor=executor,
            processes=processes,
            readiness=readiness,
            clock=clock,
            interruptions=(
                interruptions if interruptions is not None else LauncherInterruptState()
            ),
        ),
    )
    return LauncherScenario(
        launcher,
        plan,
        events,
        executor,
        processes,
        readiness,
        clock,
    )


def test_dev_script_has_valid_bash_syntax_and_is_a_thin_delegate() -> None:
    result = subprocess.run(
        ["bash", "-n", "scripts/dev.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )
    script = DEV_SCRIPT.read_text(encoding="utf-8")

    assert result.returncode == 0, result.stderr
    assert 'exec uv run python -m app.local_dev "$@"' in script
    assert all(
        fragment not in script.lower()
        for fragment in ("glmocr", "mineru", "celery", "docker compose")
    )


def test_compose_profiles_glm_and_no_longer_defines_a_worker() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")

    assert 'profiles: ["glmocr"]' in compose
    assert "  ocr:" in compose
    assert "celery_worker:" not in compose
    assert "celery_backend_venv:/workspace/backend/.venv" in compose


def test_normal_compose_uses_the_preloaded_pinned_pg_textsearch_image() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "docker/postgres/Dockerfile").read_text(encoding="utf-8")

    assert "math-reader-postgres:18-pgvector-pg-textsearch-1.3.1" in compose
    assert "context: ./docker/postgres" in compose
    assert "init-evaluation-extensions.sql" not in compose
    assert "shared_preload_libraries=pg_textsearch" in compose
    assert "current_setting('shared_preload_libraries')" in compose
    assert "pg_isready -U postgres -d math_reader" in compose
    assert "PG_TEXTSEARCH_VERSION=1.3.1" in dockerfile
    assert "PG_TEXTSEARCH_AMD64_SHA256=" in dockerfile
    assert "PG_TEXTSEARCH_ARM64_SHA256=" in dockerfile
    assert "Unsupported architecture:" in dockerfile
    assert "docker-entrypoint-initdb.d" not in dockerfile


def test_normal_compose_and_host_launch_plan_share_fixed_postgres_port() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert '"5433:5432"' in compose
    expected_urls = {
        "DATABASE_URL": (
            "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
        ),
        "SYNC_DATABASE_URL": (
            "postgresql+psycopg://postgres:postgres@localhost:5433/math_reader"
        ),
    }
    for command in (plan.backend, plan.worker):
        assert command.env is not None
        assert {name: command.env[name] for name in expected_urls} == expected_urls


def test_launch_plan_requires_resolved_embedding_inputs() -> None:
    parameters = inspect.signature(build_launch_plan).parameters

    assert parameters["vector_embedding_preference"].default is inspect.Parameter.empty
    assert parameters["embedding_device"].default is inspect.Parameter.empty


def test_glm_plan_uses_profile_host_addresses_and_one_boot_snapshot(
    tmp_path: Path,
) -> None:
    root = tmp_path / "Math Reader Workspace"
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=root,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="gpu"),
        embedding_device="cpu",
    )

    assert plan.stop_stale_glm is None
    assert plan.start_infrastructure.argv[-8:] == (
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
    assert plan.worker.env is not None
    assert plan.backend.env is not None
    assert (
        plan.worker.env[OCR_BOOT_PREFERENCE_ENV]
        == plan.backend.env[OCR_BOOT_PREFERENCE_ENV]
        == '{"provider":"glmocr"}'
    )
    assert (
        plan.worker.env[VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV]
        == plan.backend.env[VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV]
        == '{"device":"gpu"}'
    )
    assert plan.worker.env["EMBEDDING_DEVICE"] == "cpu"
    assert plan.worker.env["APP_EXTRACTION_CONCURRENCY"] == "2"
    assert plan.worker.argv[-1] == "--concurrency=1"
    assert plan.external_source_worker.argv == (
        "uv",
        "run",
        "celery",
        "-A",
        "app.celery_app",
        "worker",
        "--beat",
        "--loglevel=info",
        "--queues=math_reader.external_sources",
        "--concurrency=1",
    )


def test_mineru_plan_stops_glm_and_starts_only_shared_infrastructure() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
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


def test_no_reload_plan_builds_and_starts_stable_servers() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
        reload_enabled=False,
    )

    assert "--reload" not in plan.backend.argv
    assert plan.frontend_build is not None
    assert plan.frontend_build.argv == ("pnpm", "build")
    assert plan.frontend.argv[:2] == ("pnpm", "start")


def test_default_plan_keeps_development_reload_servers() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert "--reload" in plan.backend.argv
    assert plan.backend.env is not None
    assert plan.backend.env["FRONTEND_PORT"] == "3000"
    assert plan.frontend_build is None
    assert plan.frontend.argv[:2] == ("pnpm", "dev")
    assert plan.frontend.argv[-2:] == ("-p", "3000")


def test_explicit_environment_overrides_translated_worker_default() -> None:
    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=REPO_ROOT,
        platform_name="linux",
        environ={"APP_EXTRACTION_CONCURRENCY": "7"},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.worker.env is not None
    assert plan.worker.env["APP_EXTRACTION_CONCURRENCY"] == "7"


def test_dotenv_launch_configuration_drives_frontend_backend_and_worker(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text(
        "FRONTEND_PORT=3123\nAPP_EXTRACTION_CONCURRENCY=9\n",
        encoding="utf-8",
    )
    environment = resolve_launch_environment(root=tmp_path, environ={})

    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=tmp_path,
        platform_name="linux",
        environ=environment,
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.frontend.argv[-2:] == ("-p", "3123")
    assert plan.frontend_ready_url == "http://127.0.0.1:3123"
    assert plan.backend.env is not None
    assert plan.backend.env["FRONTEND_PORT"] == "3123"
    assert plan.worker.env is not None
    assert plan.worker.env["APP_EXTRACTION_CONCURRENCY"] == "9"


def test_process_environment_overrides_dotenv_for_both_frontend_and_backend(
    tmp_path: Path,
) -> None:
    (tmp_path / ".env").write_text("FRONTEND_PORT=3123\n", encoding="utf-8")
    environment = resolve_launch_environment(
        root=tmp_path,
        environ={"FRONTEND_PORT": "3210"},
    )

    plan = build_launch_plan(
        GlmOcrPreference(provider="glmocr"),
        root=tmp_path,
        platform_name="linux",
        environ=environment,
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.frontend.argv[-2:] == ("-p", "3210")
    assert plan.frontend_ready_url == "http://127.0.0.1:3210"
    assert plan.backend.env is not None
    assert plan.backend.env["FRONTEND_PORT"] == "3210"


@pytest.mark.parametrize(
    ("configured_value", "expected"),
    [
        (None, False),
        ("0", False),
        ("false", False),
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
        root=REPO_ROOT,
        platform_name="linux",
        environ=environ,
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.keep_compose is expected


@pytest.mark.parametrize("platform_name", ["linux", "darwin"])
def test_supported_platforms_build_posix_worker_plan(platform_name: str) -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_executable=None),
        root=REPO_ROOT,
        platform_name=platform_name,
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert "--pool=solo" not in plan.worker.argv
    assert plan.worker.argv[-1] == "--concurrency=1"


def test_microsoft_linux_release_does_not_change_linux_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    expected = build_launch_plan(
        preference,
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )
    monkeypatch.setattr(platform, "release", lambda: "microsoft-standard-WSL2")

    assert (
        build_launch_plan(
            preference,
            root=REPO_ROOT,
            platform_name="linux",
            environ={},
            vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
            embedding_device="cpu",
        )
        == expected
    )


@pytest.mark.parametrize("platform_name", ["win32", "cygwin_nt-10.0"])
def test_unsupported_platforms_fail_public_plan_boundary(platform_name: str) -> None:
    with pytest.raises(LocalDevError, match="WSL2"):
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            root=REPO_ROOT,
            platform_name=platform_name,
            environ={},
            vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
            embedding_device="cpu",
        )


def test_macos_rejects_glm_before_plan_execution() -> None:
    with pytest.raises(LocalDevError, match="not supported on macOS"):
        build_launch_plan(
            GlmOcrPreference(provider="glmocr"),
            root=REPO_ROOT,
            platform_name="darwin",
            environ={},
            vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
            embedding_device="cpu",
        )


def test_mineru_start_has_public_command_readiness_and_child_order() -> None:
    scenario = launcher_scenario()

    scenario.launcher.start()

    assert scenario.executor.required == ("docker", "pnpm", "uv")
    significant = [
        (event[0], event[1])
        for event in scenario.events
        if event[0] in {"execute", "start", "status"}
    ]
    assert significant == [
        ("execute", scenario.plan.stop_stale_glm),
        ("execute", scenario.plan.start_infrastructure),
        ("execute", scenario.plan.postgres_ready),
        ("execute", scenario.plan.redis_ready),
        ("execute", scenario.plan.migrate),
        ("start", "external-source worker"),
        ("start", "Celery worker"),
        ("start", "backend"),
        ("start", "frontend"),
        ("status", scenario.plan.backend_ready_url),
        ("status", scenario.plan.frontend_ready_url),
    ]


def test_no_reload_start_builds_frontend_before_starting_children() -> None:
    scenario = launcher_scenario(reload_enabled=False)

    scenario.launcher.start()

    assert scenario.plan.frontend_build is not None
    significant = [
        (event[0], event[1])
        for event in scenario.events
        if event[0] in {"execute", "start"}
    ]
    assert ("execute", scenario.plan.frontend_build) in significant
    assert significant.index(
        ("execute", scenario.plan.frontend_build)
    ) < significant.index(("start", "Celery worker"))


def test_glm_web_app_becomes_ready_before_worker_admission() -> None:
    scenario = launcher_scenario(provider="glmocr")
    scenario.readiness.payloads[scenario.plan.glm_models_url] = {
        "data": [{"id": "glm-ocr"}]
    }

    scenario.launcher.start()

    assert [event[1] for event in scenario.events if event[0] == "start"] == [
        "external-source worker",
        "backend",
        "frontend",
    ]
    original_poll = scenario.processes.poll

    def exit_after_worker_admission(child: ManagedChild) -> int | None:
        if len(scenario.processes.children) == 4 and child.name == "backend":
            scenario.processes.returncodes[child.process_group_id] = 0
        return original_poll(child)

    scenario.processes.poll = exit_after_worker_admission  # type: ignore[method-assign]

    assert scenario.launcher.wait() == 1
    assert [event[1] for event in scenario.events if event[0] == "start"] == [
        "external-source worker",
        "backend",
        "frontend",
        "Celery worker",
    ]
    readiness_events = [
        event for event in scenario.events if event[0] in {"status", "json"}
    ]
    assert readiness_events[-2][1] == scenario.plan.glm_health_url
    assert readiness_events[-1][1] == scenario.plan.glm_models_url


def test_glm_timeout_keeps_polling_until_a_child_exits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    scenario = launcher_scenario(provider="glmocr")
    scenario.readiness.statuses[scenario.plan.glm_health_url].extend(
        [URLError("connection refused")] * 6
    )
    scenario.launcher.start()

    original_poll = scenario.processes.poll
    polls = 0

    def exit_after_timeout(child: ManagedChild) -> int | None:
        nonlocal polls
        polls += 1
        if scenario.clock.now > scenario.plan.glm_timeout_seconds + 0.5:
            scenario.processes.returncodes[child.process_group_id] = 0
        return original_poll(child)

    scenario.processes.poll = exit_after_timeout  # type: ignore[method-assign]

    assert scenario.launcher.wait() == 1
    assert polls > 1
    output = capsys.readouterr().out
    assert "web application remains available" in output
    assert "keep checking" in output


def test_migration_failure_preserves_status_and_cleans_owned_compose() -> None:
    scenario = launcher_scenario()
    scenario.executor.failures[scenario.plan.migrate] = 17

    with pytest.raises(LaunchCommandError) as exc_info:
        scenario.launcher.run()

    assert exc_info.value.returncode == 17
    assert not scenario.processes.children
    assert any(
        event[:2] == ("execute", scenario.plan.cleanup_compose)
        for event in scenario.events
    )


def test_child_exit_during_http_readiness_is_public_launch_failure() -> None:
    scenario = launcher_scenario()
    scenario.readiness.statuses[scenario.plan.backend_ready_url].append(
        URLError("not ready")
    )
    original_start = scenario.processes.start

    def start_with_failed_backend(name: str, command: Command) -> ManagedChild:
        child = original_start(name, command)
        if name == "backend":
            scenario.processes.returncodes[child.process_group_id] = 12
        return child

    scenario.processes.start = start_with_failed_backend  # type: ignore[method-assign]

    with pytest.raises(LaunchCommandError) as exc_info:
        scenario.launcher.run()

    assert exc_info.value.returncode == 12
    assert {event[1] for event in scenario.events if event[0] == "terminate"} == {
        "external-source worker",
        "Celery worker",
        "backend",
        "frontend",
    }


def test_cleanup_terminates_reaps_every_child_then_compose() -> None:
    scenario = launcher_scenario()
    scenario.launcher.start()

    scenario.launcher.cleanup()

    names = {"external-source worker", "Celery worker", "backend", "frontend"}
    assert {event[1] for event in scenario.events if event[0] == "terminate"} == names
    assert {event[1] for event in scenario.events if event[0] == "wait"} == names
    assert not [event for event in scenario.events if event[0] == "kill"]
    assert scenario.events[-1][:2] == ("execute", scenario.plan.cleanup_compose)


def test_cleanup_force_kills_only_uncooperative_group() -> None:
    scenario = launcher_scenario(shutdown_timeout=0.1)
    scenario.processes.uncooperative.add("backend")
    scenario.launcher.start()

    scenario.launcher.cleanup()

    assert [event[1] for event in scenario.events if event[0] == "kill"] == ["backend"]
    assert scenario.clock.sleeps


def test_cleanup_continues_after_one_group_error_and_reports_it() -> None:
    scenario = launcher_scenario()
    scenario.processes.termination_errors.add("backend")
    scenario.launcher.start()

    with pytest.raises(CleanupError, match="cannot terminate backend"):
        scenario.launcher.cleanup()

    assert {event[1] for event in scenario.events if event[0] == "terminate"} == {
        "external-source worker",
        "Celery worker",
        "backend",
        "frontend",
    }
    assert any(
        event[:2] == ("execute", scenario.plan.cleanup_compose)
        for event in scenario.events
    )


def test_cleanup_honors_keep_compose_public_plan() -> None:
    scenario = launcher_scenario(keep_compose=True)
    scenario.launcher.start()

    scenario.launcher.cleanup()

    assert not any(
        event[:2] == ("execute", scenario.plan.cleanup_compose)
        for event in scenario.events
    )


def test_signal_during_spawn_is_replayed_after_owned_child_registration() -> None:
    interruptions = LauncherInterruptState()
    scenario = launcher_scenario(interruptions=interruptions)
    scenario.processes.on_start = lambda _name: interruptions.handle_signal(
        signal.SIGTERM
    )

    assert scenario.launcher.run() == 143
    assert len(scenario.processes.children) == 1
    assert [event[1] for event in scenario.events if event[0] == "terminate"] == [
        "external-source worker"
    ]


def test_spawn_registration_deferral_rejects_nesting() -> None:
    interruptions = LauncherInterruptState()

    with interruptions.defer_during_spawn_registration():
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with interruptions.defer_during_spawn_registration():
                pytest.fail("nested scope unexpectedly entered")


@pytest.mark.loopback
def test_system_process_port_owns_real_process_group(tmp_path: Path) -> None:
    port = SystemLauncherProcessPort()
    child = port.start(
        "real child",
        Command(
            (sys.executable, "-c", "import time; time.sleep(30)"),
            tmp_path,
        ),
    )
    try:
        assert child.process_group_id == child.process.pid
        assert port.group_is_alive(child)
        port.request_termination(child)
        port.wait(child, timeout=5)
        assert port.poll(child) == -signal.SIGTERM
    finally:
        if port.group_is_alive(child):
            port.force_kill(child)
            port.wait(child, timeout=5)


def test_system_executor_can_isolate_real_one_shot_command_group(
    tmp_path: Path,
) -> None:
    result = SystemLauncherExecutor().execute(
        Command(
            (
                sys.executable,
                "-c",
                "import os; print(os.getpid() == os.getpgrp())",
            ),
            tmp_path,
        ),
        capture_output=True,
        isolate_process_group=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "True"


def test_system_launcher_composition_assembles_runtime_ports() -> None:
    plan = launcher_scenario().plan
    interruptions = LauncherInterruptState()

    launcher = compose_system_local_dev_launcher(
        plan,
        interruptions=interruptions,
    )

    assert isinstance(launcher.runtime_ports.executor, SystemLauncherExecutor)
    assert isinstance(launcher.runtime_ports.processes, SystemLauncherProcessPort)
    assert isinstance(launcher.runtime_ports.readiness, UrlLauncherReadinessPort)
    assert isinstance(launcher.runtime_ports.clock, SystemLauncherClock)
    assert launcher.runtime_ports.interruptions is interruptions


def test_launcher_main_returns_failed_command_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = launcher_scenario().plan

    class Repository:
        def __init__(self, _path: Path) -> None:
            pass

        def read_ocr(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

        def read_vector_embeddings(self):
            return DEFAULT_VECTOR_EMBEDDING_PREFERENCE

    class FailingLauncher:
        def run(self) -> int:
            raise LaunchCommandError(plan.migrate, 23)

    monkeypatch.setattr(
        local_dev_module, "ApplicationPreferencesRepository", Repository
    )
    monkeypatch.setattr(
        local_dev_module,
        "build_launch_plan",
        lambda _preference, **_kwargs: plan,
    )
    monkeypatch.setattr(
        local_dev_module,
        "compose_system_local_dev_launcher",
        lambda launch_plan, *, interruptions: FailingLauncher(),
    )
    monkeypatch.setattr(local_dev_module, "_install_signal_handlers", lambda _state: {})
    monkeypatch.setattr(local_dev_module, "_restore_signal_handlers", lambda _old: None)

    assert local_dev_module.main() == 23


@pytest.mark.parametrize(
    ("process_frontend_port", "expected_frontend_port"),
    [(None, "3123"), ("3210", "3210")],
)
def test_launcher_main_resolves_dotenv_precedence_and_disables_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    process_frontend_port: str | None,
    expected_frontend_port: str,
) -> None:
    plan = launcher_scenario().plan
    received_reload_enabled: list[bool] = []
    received_frontend_ports: list[str] = []
    (tmp_path / ".env").write_text("FRONTEND_PORT=3123\n", encoding="utf-8")
    monkeypatch.setattr(local_dev_module, "REPOSITORY_ROOT", tmp_path)
    if process_frontend_port is None:
        monkeypatch.delenv("FRONTEND_PORT", raising=False)
    else:
        monkeypatch.setenv("FRONTEND_PORT", process_frontend_port)

    class Repository:
        def __init__(self, _path: Path) -> None:
            pass

        def read_ocr(self):
            return MineruOcrPreference(provider="mineru", mineru_executable=None)

        def read_vector_embeddings(self):
            return VectorEmbeddingPreference(device="cpu")

    class SuccessfulLauncher:
        def run(self) -> int:
            return 0

    def build_plan(
        _preference,
        *,
        root: Path,
        platform_name: str,
        environ,
        reload_enabled: bool,
        vector_embedding_preference: VectorEmbeddingPreference,
        embedding_device: str,
    ):
        assert root == tmp_path
        assert platform_name == sys.platform
        assert isinstance(environ, dict)
        received_frontend_ports.append(environ["FRONTEND_PORT"])
        received_reload_enabled.append(reload_enabled)
        assert vector_embedding_preference.device == "cpu"
        assert embedding_device == "cpu"
        return plan

    monkeypatch.setattr(
        local_dev_module, "ApplicationPreferencesRepository", Repository
    )
    monkeypatch.setattr(local_dev_module, "build_launch_plan", build_plan)
    monkeypatch.setattr(
        local_dev_module,
        "compose_system_local_dev_launcher",
        lambda launch_plan, *, interruptions: SuccessfulLauncher(),
    )
    monkeypatch.setattr(local_dev_module, "_install_signal_handlers", lambda _state: {})
    monkeypatch.setattr(local_dev_module, "_restore_signal_handlers", lambda _old: None)

    assert local_dev_module.main(("--no-reload",)) == 0
    assert received_frontend_ports == [expected_frontend_port]
    assert received_reload_enabled == [False]


def test_documentation_describes_supported_local_startup_contract() -> None:
    readme = README.read_text(encoding="utf-8")
    frontend_readme = FRONTEND_README.read_text(encoding="utf-8")
    readme_normalized = " ".join(readme.split())
    frontend_normalized = " ".join(frontend_readme.split())

    # The top-level README documents the production startup path.
    assert "scripts/prod.sh up" in readme
    assert "scripts/prod.sh down" in readme
    assert "native windows is not supported" in readme_normalized.lower()

    # The frontend README documents the local dev launcher contract.
    assert "./scripts/dev.sh" in frontend_readme
    assert "Linux, macOS, and WSL2" in frontend_normalized
    assert "native windows and cygwin are unsupported" in frontend_normalized.lower()
    assert "MATH_READER_OCR_BOOT_PREFERENCE" in frontend_readme
