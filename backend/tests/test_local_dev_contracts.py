from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from io import BytesIO, StringIO
import inspect
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import URLError

import pytest

import app.local_dev as local_dev_module
import app.local_dev_logs as local_dev_logs_module
from app.local_dev import (
    CleanupError,
    Command,
    LaunchCommandError,
    LauncherInterrupted,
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
)
from app.local_dev_logs import LocalDevLogError, LocalDevLogRun
from app.observability.logging import DEV_LOG_COMPONENT_ENV, DEV_RUN_ID_ENV
from app.settings.application_preferences import (
    DEFAULT_VECTOR_EMBEDDING_PREFERENCE,
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
    VectorEmbeddingPreference,
)
from app.settings.vector_embedding_runtime import resolve_vector_embedding_device
from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_SCRIPT = REPO_ROOT / "scripts" / "dev.sh"
COMPOSE_FILE = REPO_ROOT / "compose.yaml"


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


def test_vector_embedding_device_falls_back_when_gpu_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert (
        resolve_vector_embedding_device(VectorEmbeddingPreference(device="gpu"))
        == "cpu"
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

    def finalize_output(self, child: ManagedChild, timeout: float) -> None:
        self.events.append(("finalize_output", child.name, timeout))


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


class FakeRunLogs:
    run_id = "20260826T120000.000000Z-0123456789abcdef0123456789abcdef"

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.messages: list[tuple[str, bool]] = []
        self.closed = False

    def write_launcher(self, message: str, *, error: bool = False) -> None:
        self.messages.append((message, error))

    def close(self) -> None:
        self.closed = True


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
        else MineruOcrPreference(provider="mineru", mineru_path=None)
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


def test_compose_profiles_glm_and_reuses_the_backend_environment() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")

    assert 'profiles: ["glmocr"]' in compose
    assert "  ocr:" in compose
    assert "celery_backend_venv:/workspace/backend/.venv" in compose


def test_normal_compose_uses_the_preloaded_pinned_pg_textsearch_image() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "docker/postgres/Dockerfile").read_text(encoding="utf-8")

    assert "math-reader-postgres:18-pgvector-pg-textsearch-1.3.1" in compose
    assert "context: ./docker/postgres" in compose
    assert "shared_preload_libraries=pg_textsearch" in compose
    assert "current_setting('shared_preload_libraries')" in compose
    assert "pg_isready -U postgres -d math_reader" in compose
    assert "PG_TEXTSEARCH_VERSION=1.3.1" in dockerfile
    assert "PG_TEXTSEARCH_AMD64_SHA256=" in dockerfile
    assert "PG_TEXTSEARCH_ARM64_SHA256=" in dockerfile
    assert "Unsupported architecture:" in dockerfile


def test_normal_compose_and_host_launch_plan_share_fixed_postgres_port() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_path=None),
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
        MineruOcrPreference(provider="mineru", mineru_path=None),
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


def test_mineru_plan_propagates_canonical_configured_path_to_boot_snapshot() -> None:
    configured_path = "/opt/MinerU Install"
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_path=configured_path),
        root=REPO_ROOT,
        platform_name="linux",
        environ={},
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.worker.env is not None
    assert plan.backend.env is not None
    expected = {"provider": "mineru", "mineru_path": configured_path}
    assert json.loads(plan.worker.env[OCR_BOOT_PREFERENCE_ENV]) == expected
    assert json.loads(plan.backend.env[OCR_BOOT_PREFERENCE_ENV]) == expected
    assert "mineru_executable" not in plan.worker.env[OCR_BOOT_PREFERENCE_ENV]


def test_no_reload_plan_builds_and_starts_stable_servers() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_path=None),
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
        MineruOcrPreference(provider="mineru", mineru_path=None),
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
    assert plan.frontend.env is not None
    assert plan.frontend.env["NEXT_PUBLIC_API_URL"] == "http://localhost:8000"
    assert plan.frontend.env["MATH_READER_INTERNAL_API_URL"] == "http://localhost:8000"


def test_launch_plan_configures_one_public_and_internal_frontend_backend() -> None:
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_path=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={
            "NEXT_PUBLIC_API_URL": "https://browser-api.test",
            "MATH_READER_INTERNAL_API_URL": "http://host-api.test:8123",
        },
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
    )

    assert plan.frontend.env is not None
    assert plan.frontend.env["NEXT_PUBLIC_API_URL"] == "https://browser-api.test"
    assert (
        plan.frontend.env["MATH_READER_INTERNAL_API_URL"] == "http://host-api.test:8123"
    )


def test_launch_plan_propagates_one_run_id_with_bounded_component_context() -> None:
    run_id = "20260826T120000.000000Z-0123456789abcdef0123456789abcdef"
    plan = build_launch_plan(
        MineruOcrPreference(provider="mineru", mineru_path=None),
        root=REPO_ROOT,
        platform_name="linux",
        environ={
            DEV_RUN_ID_ENV: "untrusted-override",
            DEV_LOG_COMPONENT_ENV: "untrusted-component",
        },
        vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
        embedding_device="cpu",
        run_id=run_id,
    )

    expected_components = (
        (plan.backend, "backend"),
        (plan.frontend, "frontend"),
        (plan.worker, "celery-worker"),
        (plan.external_source_worker, "external-source-worker"),
    )
    for command, component in expected_components:
        assert command.env is not None
        assert command.env[DEV_RUN_ID_ENV] == run_id
        assert command.env[DEV_LOG_COMPONENT_ENV] == component


def test_launch_plan_rejects_invalid_run_id() -> None:
    with pytest.raises(LocalDevError, match="run ID is invalid"):
        build_launch_plan(
            MineruOcrPreference(provider="mineru", mineru_path=None),
            root=REPO_ROOT,
            platform_name="linux",
            environ={},
            vector_embedding_preference=VectorEmbeddingPreference(device="cpu"),
            embedding_device="cpu",
            run_id="../../outside",
        )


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
        MineruOcrPreference(provider="mineru", mineru_path=None),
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
        MineruOcrPreference(provider="mineru", mineru_path=None),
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
    preference = MineruOcrPreference(provider="mineru", mineru_path=None)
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
            MineruOcrPreference(provider="mineru", mineru_path=None),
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

    assert scenario.executor.required == ("docker", "pnpm", "uv", "curl")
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
        ("execute", scenario.plan.external_source_dispatch),
        ("start", "Celery worker"),
        ("start", "backend"),
        ("start", "frontend"),
        ("status", scenario.plan.backend_ready_url),
        ("status", scenario.plan.frontend_ready_url),
    ]


def test_system_executor_reports_missing_curl_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discovered: list[str] = []

    def find_command(command: str) -> str | None:
        discovered.append(command)
        return None if command == "curl" else f"/usr/bin/{command}"

    monkeypatch.setattr(local_dev_module.shutil, "which", find_command)

    with pytest.raises(LocalDevError, match="Missing required command: curl"):
        SystemLauncherExecutor().require_commands(("docker", "pnpm", "uv", "curl"))

    assert discovered == ["docker", "pnpm", "uv", "curl"]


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


def test_local_dev_logs_create_one_run_and_prune_by_age_and_count(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 8, 26, 12, tzinfo=UTC)
    logs = LocalDevLogRun.create(tmp_path, now=now, max_runs=3)
    first_directory = logs.directory
    logs.close()
    assert first_directory.parent == (tmp_path / ".runtime" / "logs").resolve()
    assert [path for path in logs.logs_root.iterdir() if path.is_dir()] == [
        first_directory
    ]

    old_run = logs.logs_root / (
        "20260801T120000.000000Z-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )
    old_run.mkdir()
    unrelated = logs.logs_root / "operator-notes"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep", encoding="utf-8")
    old_timestamp = (now - timedelta(days=8)).timestamp()
    os.utime(old_run, (old_timestamp, old_timestamp))
    for offset in range(4):
        run = LocalDevLogRun.create(
            tmp_path,
            now=now + timedelta(seconds=offset + 1),
            max_runs=3,
        )
        run.close()

    retained = [
        path
        for path in logs.logs_root.iterdir()
        if path.is_dir() and not path.is_symlink() and path != unrelated
    ]
    assert len(retained) == 3
    assert old_run not in retained
    assert first_directory not in retained
    assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_local_dev_logs_reject_symlink_escape_without_pruning_outside(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    outside = tmp_path / "outside"
    repository.mkdir()
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    runtime = repository / ".runtime"
    runtime.mkdir()
    (runtime / "logs").symlink_to(outside, target_is_directory=True)

    with pytest.raises(LocalDevLogError, match="must not be a symlink"):
        LocalDevLogRun.create(repository)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_local_dev_log_rotation_bounds_segments_and_retains_newest_text(
    tmp_path: Path,
) -> None:
    output = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=output,
        terminal_stderr=StringIO(),
        max_file_bytes=64,
        backup_count=2,
    )
    for index in range(20):
        logs.write_launcher(f"diagnostic-{index:02d}")
    logs.close()

    segments = sorted(logs.directory.glob("launcher.log*"))
    assert len(segments) == 3
    assert all(path.stat().st_size <= 64 for path in segments)
    newest = (logs.directory / "launcher.log").read_text(encoding="utf-8")
    assert "diagnostic-19" in newest
    assert "diagnostic-19" in output.getvalue()


def test_system_capture_retains_and_tees_malformed_stdout_and_stderr(
    tmp_path: Path,
) -> None:
    terminal_stdout = StringIO()
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=terminal_stderr,
    )
    port = SystemLauncherProcessPort(logs)
    child = port.start(
        "backend",
        Command(
            (
                sys.executable,
                "-c",
                (
                    "import os; "
                    "os.write(1, b'backend-out\\xff\\n'); "
                    "os.write(2, b'backend-err\\xfe\\n')"
                ),
            ),
            tmp_path,
        ),
    )
    port.wait(child, timeout=5)
    port.finalize_output(child, timeout=5)
    logs.close()

    retained = (logs.directory / "backend.log").read_text(encoding="utf-8")
    assert "backend-out�" in retained
    assert "backend-err�" in retained
    assert "backend-out�" in terminal_stdout.getvalue()
    assert "backend-err�" in terminal_stderr.getvalue()
    assert port.poll(child) == 0
    assert not port.group_is_alive(child)


def test_system_executor_retains_and_tees_synchronous_command_output(
    tmp_path: Path,
) -> None:
    terminal_stdout = StringIO()
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=terminal_stderr,
    )

    result = SystemLauncherExecutor(logs).execute(
        Command(
            (
                sys.executable,
                "-c",
                (
                    "import os; "
                    "os.write(1, b'launcher-out\\xff\\n'); "
                    "os.write(2, b'launcher-err\\xfe\\n')"
                ),
            ),
            tmp_path,
        )
    )
    logs.close()

    retained = (logs.directory / "launcher.log").read_text(encoding="utf-8")
    assert result.returncode == 0
    assert result.stdout is None
    assert result.stderr is None
    assert "launcher-out�" in terminal_stdout.getvalue()
    assert "launcher-err�" in terminal_stderr.getvalue()
    assert "launcher-out�" in retained
    assert "launcher-err�" in retained
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_retains_failed_command_output_and_status(
    tmp_path: Path,
) -> None:
    terminal_stdout = StringIO()
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=terminal_stderr,
    )
    command = Command(
        (
            sys.executable,
            "-c",
            (
                "import sys; print('migration diagnostic'); "
                "print('migration failed', file=sys.stderr); sys.exit(23)"
            ),
        ),
        tmp_path,
    )

    with pytest.raises(LaunchCommandError) as raised:
        SystemLauncherExecutor(logs).execute(command)
    logs.close()

    retained = (logs.directory / "launcher.log").read_text(encoding="utf-8")
    assert raised.value.command is command
    assert raised.value.returncode == 23
    assert "migration diagnostic" in terminal_stdout.getvalue()
    assert "migration failed" in terminal_stderr.getvalue()
    assert "migration diagnostic" in retained
    assert "migration failed" in retained


def test_system_executor_drains_and_bounds_noisy_synchronous_output(
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
        max_file_bytes=2 * 1024,
        backup_count=2,
    )

    result = SystemLauncherExecutor(logs).execute(
        Command(
            (
                sys.executable,
                "-c",
                (
                    "import os; os.write(1, b'x' * 262144 + b'out-done\\n'); "
                    "os.write(2, b'y' * 262144 + b'err-done\\n')"
                ),
            ),
            tmp_path,
        )
    )
    logs.close()

    segments = sorted(logs.directory.glob("launcher.log*"))
    retained = "".join(path.read_text(encoding="utf-8") for path in segments)
    assert result.returncode == 0
    assert len(segments) == 3
    assert all(path.stat().st_size <= 2 * 1024 for path in segments)
    assert "err-done" in retained
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_probe_output_remains_private_with_active_logs(
    tmp_path: Path,
) -> None:
    terminal_stdout = StringIO()
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=terminal_stderr,
    )

    result = SystemLauncherExecutor(logs).execute(
        Command(
            (
                sys.executable,
                "-c",
                (
                    "import sys; print('private probe output'); "
                    "print('private probe error', file=sys.stderr)"
                ),
            ),
            tmp_path,
        ),
        capture_output=True,
    )
    logs.close()

    assert result.stdout.strip() == "private probe output"
    assert result.stderr.strip() == "private probe error"
    assert terminal_stdout.getvalue() == ""
    assert terminal_stderr.getvalue() == ""
    assert not (logs.directory / "launcher.log").exists()


def test_system_executor_capture_failure_preserves_failed_command_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    terminal_stdout = StringIO()
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=terminal_stderr,
    )
    sink = logs._sink("launcher")

    def fail_write(_text: str) -> None:
        raise OSError("launcher log unavailable")

    monkeypatch.setattr(sink, "write", fail_write)
    command = Command(
        (
            sys.executable,
            "-c",
            "import sys; print('actionable output'); sys.exit(29)",
        ),
        tmp_path,
    )

    with pytest.raises(LaunchCommandError) as raised:
        SystemLauncherExecutor(logs).execute(command)
    logs.close()

    assert raised.value.returncode == 29
    assert "actionable output" in terminal_stdout.getvalue()
    assert "Output capture for launcher encountered errors" in (
        terminal_stderr.getvalue()
    )


def test_capture_setup_failure_preserves_status_observed_during_abort_settlement() -> (
    None
):
    class SettlingProcess:
        def __init__(self) -> None:
            self.pid = 4321
            self.stdout = BytesIO()
            self.stderr = BytesIO()
            self.killed = False

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            self.killed = True

        def wait(self, *, timeout: float) -> int:
            assert (
                timeout == local_dev_module._SYNCHRONOUS_PROCESS_ABORT_TIMEOUT_SECONDS
            )
            return 37

    process = SettlingProcess()
    returncode = SystemLauncherExecutor._settle_aborted_process(
        process,  # type: ignore[arg-type]
        isolate_process_group=False,
    )

    assert process.killed
    assert returncode == 37


def _pipe_holding_descendant_command(
    tmp_path: Path,
    marker: Path,
    *,
    returncode: int,
) -> Command:
    return Command(
        (
            sys.executable,
            "-c",
            (
                "import os, pathlib, signal, subprocess, sys; "
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import signal; signal.pause()']); "
                f"pathlib.Path({str(marker)!r}).write_text("
                "f'{os.getpid()} {child.pid}', encoding='utf-8'); "
                f"sys.exit({returncode})"
            ),
        ),
        tmp_path,
    )


def _terminate_pipe_holding_descendant(marker: Path) -> None:
    if not marker.exists():
        return
    process_group_id, _ = map(int, marker.read_text(encoding="utf-8").split())
    try:
        os.killpg(process_group_id, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _process_is_running(process_id: int) -> bool:
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    stat_path = Path(f"/proc/{process_id}/stat")
    if stat_path.exists():
        try:
            return stat_path.read_text(encoding="ascii").split(") ", 1)[1][0] != "Z"
        except (OSError, IndexError):
            pass
    return True


def test_system_executor_bounds_inherited_pipe_eof_after_root_exit(
    tmp_path: Path,
) -> None:
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=terminal_stderr,
    )
    marker = tmp_path / "pipe-holder.txt"
    started = time.monotonic()
    try:
        result = SystemLauncherExecutor(
            logs,
            capture_eof_timeout_seconds=0.05,
            capture_retire_timeout_seconds=0.5,
        ).execute(
            _pipe_holding_descendant_command(tmp_path, marker, returncode=0),
            isolate_process_group=True,
        )
    finally:
        _terminate_pipe_holding_descendant(marker)
        logs.close()

    assert result.returncode == 0
    assert time.monotonic() - started < 1.0
    assert "Synchronous command output capture failed: LocalDevLogError" in (
        terminal_stderr.getvalue()
    )
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_preserves_nonzero_status_after_forced_capture_retirement(
    tmp_path: Path,
) -> None:
    terminal_stderr = StringIO()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=terminal_stderr,
    )
    marker = tmp_path / "failing-pipe-holder.txt"
    command = _pipe_holding_descendant_command(tmp_path, marker, returncode=37)
    try:
        with pytest.raises(LaunchCommandError) as raised:
            SystemLauncherExecutor(
                logs,
                capture_eof_timeout_seconds=0.05,
                capture_retire_timeout_seconds=0.5,
            ).execute(command, isolate_process_group=True)
    finally:
        _terminate_pipe_holding_descendant(marker)
        logs.close()

    assert raised.value.command is command
    assert raised.value.returncode == 37
    assert "Synchronous command output capture failed: LocalDevLogError" in (
        terminal_stderr.getvalue()
    )
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_preserves_control_flow_during_capture_finalization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    marker = tmp_path / "interrupted-pipe-holder.txt"
    interruption = LauncherInterrupted(130)

    def interrupt_finalization(_capture, _timeout):
        raise interruption

    monkeypatch.setattr(
        local_dev_module.ChildOutputCapture,
        "finalize",
        interrupt_finalization,
    )
    try:
        with pytest.raises(LauncherInterrupted) as raised:
            SystemLauncherExecutor(
                logs,
                capture_eof_timeout_seconds=0.5,
                capture_retire_timeout_seconds=0.5,
            ).execute(
                _pipe_holding_descendant_command(tmp_path, marker, returncode=0),
                isolate_process_group=True,
            )
    finally:
        _terminate_pipe_holding_descendant(marker)
        logs.close()

    assert raised.value is interruption
    assert raised.value.exit_code == 130
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_retires_capture_waiting_for_terminal_lock(
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    logs._terminal_lock.acquire()
    started = time.monotonic()
    try:
        result = SystemLauncherExecutor(
            logs,
            capture_eof_timeout_seconds=0.05,
            capture_retire_timeout_seconds=0.1,
        ).execute(
            Command((sys.executable, "-c", "print('blocked terminal')"), tmp_path)
        )
    finally:
        logs._terminal_lock.release()
        logs.close()

    assert result.returncode == 0
    assert time.monotonic() - started < 0.75
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_drops_output_when_terminal_backpressure_would_block(
    tmp_path: Path,
) -> None:
    read_descriptor, write_descriptor = os.pipe()
    os.set_blocking(write_descriptor, False)
    try:
        while True:
            os.write(write_descriptor, b"x" * 64 * 1024)
    except BlockingIOError:
        pass
    os.set_blocking(write_descriptor, True)
    terminal_stdout = os.fdopen(write_descriptor, "w", buffering=1, closefd=False)
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=terminal_stdout,
        terminal_stderr=StringIO(),
    )
    started = time.monotonic()
    try:
        result = SystemLauncherExecutor(
            logs,
            capture_eof_timeout_seconds=0.05,
            capture_retire_timeout_seconds=0.1,
        ).execute(
            Command((sys.executable, "-c", "print('blocked terminal')"), tmp_path)
        )
    finally:
        logs.close()
        terminal_stdout.close()
        os.close(write_descriptor)
        os.close(read_descriptor)

    assert result.returncode == 0
    assert time.monotonic() - started < 0.75
    assert "blocked terminal" in (logs.directory / "launcher.log").read_text(
        encoding="utf-8"
    )
    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_capture_finalize_bounds_error_reporting_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    sink = logs._sink("launcher")

    def fail_write(_text: str) -> None:
        raise OSError("launcher log unavailable")

    monkeypatch.setattr(sink, "write", fail_write)
    process = subprocess.Popen(
        (sys.executable, "-c", "print('capture diagnostic')"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    assert process.stderr is not None
    capture = logs.capture_child(
        "launcher",
        stdout_pipe=process.stdout,
        stderr_pipe=process.stderr,
    )
    assert process.wait(timeout=1) == 0
    settlement_deadline = time.monotonic() + 1
    while not capture.settled and time.monotonic() < settlement_deadline:
        time.sleep(0.01)
    assert capture.settled

    logs._terminal_lock.acquire()
    started = time.monotonic()
    try:
        capture.finalize(0.05)
    finally:
        logs._terminal_lock.release()
        logs.close()

    assert time.monotonic() - started < 0.5


def test_partial_capture_start_failure_retires_started_helper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    emit_entered = threading.Event()
    original_emit = local_dev_logs_module.ChildOutputCapture._emit
    original_start = local_dev_logs_module.Thread.start

    def observed_emit(capture, text, terminal):
        emit_entered.set()
        original_emit(capture, text, terminal)

    def fail_second_start(thread):
        if thread.name == "dev-log-launcher-stderr":
            raise OSError("cannot start stderr capture")
        original_start(thread)
        assert emit_entered.wait(timeout=1)

    monkeypatch.setattr(
        local_dev_logs_module.ChildOutputCapture, "_emit", observed_emit
    )
    monkeypatch.setattr(local_dev_logs_module.Thread, "start", fail_second_start)
    logs._terminal_lock.acquire()
    try:
        with pytest.raises(OSError, match="cannot start stderr capture"):
            SystemLauncherExecutor(logs).execute(
                Command(
                    (
                        sys.executable,
                        "-c",
                        "import time; print('partial capture', flush=True); time.sleep(30)",
                    ),
                    tmp_path,
                ),
                isolate_process_group=True,
            )
    finally:
        logs._terminal_lock.release()
        logs.close()

    assert not any(
        thread.name.startswith("dev-log-launcher-") for thread in threading.enumerate()
    )


def test_system_executor_capture_setup_failure_kills_isolated_process_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    spawned: list[subprocess.Popen[bytes]] = []
    descendant_pids: list[int] = []
    original_popen = local_dev_module.subprocess.Popen

    def recording_popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        spawned.append(process)
        return process

    def fail_capture(*_args, stdout_pipe, **_kwargs):
        ready = stdout_pipe.readline().decode("ascii").split()
        assert ready[0] == "ready"
        descendant_pids.append(int(ready[1]))
        raise OSError("cannot start launcher capture")

    monkeypatch.setattr(local_dev_module.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(logs, "capture_child", fail_capture)
    command = Command(
        (
            sys.executable,
            "-c",
            (
                "import signal, subprocess, sys; "
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import signal; signal.pause()']); "
                "print(f'ready {child.pid}', flush=True); signal.pause()"
            ),
        ),
        tmp_path,
    )

    try:
        with pytest.raises(OSError, match="cannot start launcher capture"):
            SystemLauncherExecutor(logs).execute(
                command,
                isolate_process_group=True,
            )
    finally:
        logs.close()

    assert len(spawned) == 1
    assert len(descendant_pids) == 1
    assert spawned[0].poll() == -signal.SIGKILL
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if not _process_is_running(descendant_pids[0]):
            break
        time.sleep(0.01)
    else:
        pytest.fail("isolated capture-setup descendant remained alive")


def test_capture_setup_failure_kills_unregistered_process_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )
    spawned: list[subprocess.Popen[bytes]] = []
    original_popen = local_dev_module.subprocess.Popen

    def recording_popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        spawned.append(process)
        return process

    def fail_capture(*_args, **_kwargs):
        raise OSError("cannot open component log")

    monkeypatch.setattr(local_dev_module.subprocess, "Popen", recording_popen)
    monkeypatch.setattr(logs, "capture_child", fail_capture)

    with pytest.raises(OSError, match="cannot open component log"):
        SystemLauncherProcessPort(logs).start(
            "backend",
            Command(
                (sys.executable, "-c", "import time; time.sleep(30)"),
                tmp_path,
            ),
        )

    assert len(spawned) == 1
    assert spawned[0].poll() == -signal.SIGKILL
    with pytest.raises(ProcessLookupError):
        os.killpg(spawned[0].pid, 0)
    logs.close()


def test_system_capture_drains_noisy_children_without_cross_child_blocking(
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
        max_file_bytes=32 * 1024,
    )
    port = SystemLauncherProcessPort(logs)
    noisy = port.start(
        "backend",
        Command(
            (
                sys.executable,
                "-c",
                "import os; os.write(1, b'x' * 262144); os.write(2, b'y' * 262144)",
            ),
            tmp_path,
        ),
    )
    quiet = port.start(
        "frontend",
        Command(
            (sys.executable, "-c", "print('quiet-child-settled')"),
            tmp_path,
        ),
    )
    port.wait(quiet, timeout=5)
    port.wait(noisy, timeout=5)
    port.finalize_output(quiet, timeout=5)
    port.finalize_output(noisy, timeout=5)
    logs.close()

    assert "quiet-child-settled" in (logs.directory / "frontend.log").read_text(
        encoding="utf-8"
    )
    assert all(
        path.stat().st_size <= 32 * 1024 for path in logs.directory.glob("backend.log*")
    )
    assert not any(
        thread.name.startswith(("dev-log-backend-", "dev-log-frontend-"))
        for thread in threading.enumerate()
    )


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


def test_system_executor_logged_command_preserves_process_group_isolation(
    tmp_path: Path,
) -> None:
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )

    result = SystemLauncherExecutor(logs).execute(
        Command(
            (
                sys.executable,
                "-c",
                "import os; print(os.getpid() == os.getpgrp())",
            ),
            tmp_path,
        ),
        isolate_process_group=True,
    )
    logs.close()

    assert result.returncode == 0
    assert "True" in (logs.directory / "launcher.log").read_text(encoding="utf-8")


def test_system_launcher_composition_assembles_runtime_ports(tmp_path: Path) -> None:
    plan = launcher_scenario().plan
    interruptions = LauncherInterruptState()
    logs = LocalDevLogRun.create(
        tmp_path,
        terminal_stdout=StringIO(),
        terminal_stderr=StringIO(),
    )

    launcher = compose_system_local_dev_launcher(
        plan,
        interruptions=interruptions,
        logs=logs,
    )

    assert isinstance(launcher.runtime_ports.executor, SystemLauncherExecutor)
    assert launcher.runtime_ports.executor._logs is logs
    assert isinstance(launcher.runtime_ports.processes, SystemLauncherProcessPort)
    assert isinstance(launcher.runtime_ports.readiness, UrlLauncherReadinessPort)
    assert isinstance(launcher.runtime_ports.clock, SystemLauncherClock)
    assert launcher.runtime_ports.interruptions is interruptions
    logs.close()


def test_launcher_main_returns_failed_command_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = launcher_scenario().plan
    fake_logs = FakeRunLogs(REPO_ROOT / ".runtime" / "logs" / "fake-run")

    class Repository:
        def __init__(self, _path: Path) -> None:
            pass

        def read_ocr(self):
            return MineruOcrPreference(provider="mineru", mineru_path=None)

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
        lambda launch_plan, *, interruptions, logs: FailingLauncher(),
    )
    monkeypatch.setattr(
        local_dev_module.LocalDevLogRun,
        "create",
        lambda _root: fake_logs,
    )
    monkeypatch.setattr(local_dev_module, "_install_signal_handlers", lambda _state: {})
    monkeypatch.setattr(local_dev_module, "_restore_signal_handlers", lambda _old: None)

    assert local_dev_module.main() == 23
    assert fake_logs.messages[0] == (f"Logs: {fake_logs.directory}", False)
    assert (
        sum(
            message == f"Logs: {fake_logs.directory}"
            for message, _error in fake_logs.messages
        )
        == 1
    )
    assert fake_logs.messages[-1][1] is True
    assert fake_logs.closed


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
    fake_logs = FakeRunLogs(tmp_path / ".runtime" / "logs" / "fake-run")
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
            return MineruOcrPreference(provider="mineru", mineru_path=None)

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
        run_id: str,
    ):
        assert root == tmp_path
        assert platform_name == sys.platform
        assert isinstance(environ, dict)
        received_frontend_ports.append(environ["FRONTEND_PORT"])
        received_reload_enabled.append(reload_enabled)
        assert vector_embedding_preference.device == "cpu"
        assert embedding_device == "cpu"
        assert run_id == fake_logs.run_id
        return plan

    monkeypatch.setattr(
        local_dev_module, "ApplicationPreferencesRepository", Repository
    )
    monkeypatch.setattr(local_dev_module, "build_launch_plan", build_plan)
    monkeypatch.setattr(
        local_dev_module,
        "compose_system_local_dev_launcher",
        lambda launch_plan, *, interruptions, logs: SuccessfulLauncher(),
    )
    monkeypatch.setattr(
        local_dev_module.LocalDevLogRun,
        "create",
        lambda _root: fake_logs,
    )
    monkeypatch.setattr(local_dev_module, "_install_signal_handlers", lambda _state: {})
    monkeypatch.setattr(local_dev_module, "_restore_signal_handlers", lambda _old: None)

    assert local_dev_module.main(("--no-reload",)) == 0
    assert received_frontend_ports == [expected_frontend_port]
    assert received_reload_enabled == [False]
    assert fake_logs.closed
