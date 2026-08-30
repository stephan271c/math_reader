from __future__ import annotations

import inspect
import json
from pathlib import Path
import platform

import pytest

from app.local_dev import LocalDevError, build_launch_plan, resolve_launch_environment
from app.observability.logging import DEV_LOG_COMPONENT_ENV, DEV_RUN_ID_ENV
from app.settings.application_preferences import (
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    VECTOR_EMBEDDING_BOOT_PREFERENCE_ENV,
    VectorEmbeddingPreference,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "compose.yaml"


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
