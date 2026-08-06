from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest


REPOSITORY_ROOT = Path(__file__).parents[2]


def _render_compose(**environment: str) -> dict[str, object]:
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "--profile",
            "glmocr",
            "--file",
            str(REPOSITORY_ROOT / "compose.prod.yaml"),
            "config",
            "--format",
            "json",
        ],
        cwd=REPOSITORY_ROOT,
        env={
            **os.environ,
            "MATH_READER_OCR_BOOT_PREFERENCE": '{"provider":"glmocr"}',
            **environment,
        },
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(result.stdout)


def _published_port(service: dict[str, object]) -> tuple[str, str]:
    [port] = service["ports"]
    return port["host_ip"], port["published"]


@pytest.mark.toolchain
def test_compose_uses_loopback_ports_scoped_contexts_and_matching_cors_port() -> None:
    default = _render_compose()
    custom = _render_compose(
        BACKEND_PORT="8123",
        FRONTEND_PORT="3123",
    )

    default_services = default["services"]
    custom_services = custom["services"]
    assert _published_port(default_services["backend"]) == ("127.0.0.1", "8000")
    assert _published_port(default_services["frontend"]) == ("127.0.0.1", "3000")
    assert _published_port(custom_services["backend"]) == ("127.0.0.1", "8123")
    assert _published_port(custom_services["frontend"]) == ("127.0.0.1", "3123")
    assert custom_services["backend"]["environment"]["FRONTEND_PORT"] == "3123"
    assert custom_services["frontend"]["build"]["args"]["NEXT_PUBLIC_API_URL"] == (
        "http://localhost:8123"
    )

    backend_context = str(REPOSITORY_ROOT / "backend")
    frontend_context = str(REPOSITORY_ROOT / "frontend")
    for service_name in ("migrate", "backend", "worker"):
        assert default_services[service_name]["build"] == {
            "context": backend_context,
            "dockerfile": "Dockerfile",
        }
    assert default_services["frontend"]["build"]["context"] == frontend_context
    assert default_services["frontend"]["build"]["dockerfile"] == "Dockerfile"


def _export_context(context: Path, destination: Path) -> None:
    subprocess.run(
        [
            "docker",
            "buildx",
            "build",
            "--file",
            "-",
            "--output",
            f"type=local,dest={destination}",
            str(context),
        ],
        input="FROM scratch\nCOPY . /\n",
        capture_output=True,
        check=True,
        text=True,
    )


def _assert_no_private_or_research_outputs(export: Path) -> None:
    relative_paths = {path.relative_to(export) for path in export.rglob("*")}
    assert not any(
        path.name == ".env" or path.name.startswith(".env.") for path in relative_paths
    )
    assert not any(
        component in {"datasets", "reports", "test-results", "playwright-report"}
        for path in relative_paths
        for component in path.parts
    )


@pytest.mark.toolchain
def test_effective_docker_contexts_exclude_local_state_and_keep_runtime_inputs(
    tmp_path: Path,
) -> None:
    backend_export = tmp_path / "backend"
    frontend_export = tmp_path / "frontend"
    _export_context(REPOSITORY_ROOT / "backend", backend_export)
    _export_context(REPOSITORY_ROOT / "frontend", frontend_export)
    _assert_no_private_or_research_outputs(backend_export)
    _assert_no_private_or_research_outputs(frontend_export)

    assert not (backend_export / ".venv").exists()
    assert not (backend_export / "tests").exists()
    assert not (backend_export / ".pytest_cache").exists()
    assert (backend_export / "app").is_dir()
    assert (backend_export / "core").is_dir()
    assert (backend_export / "alembic").is_dir()
    assert (
        backend_export / "doc_processing" / "prompts" / "extract_statements.md"
    ).is_file()
    assert (
        backend_export
        / "doc_processing"
        / "latex_utils"
        / "statements"
        / "statement_types.json"
    ).is_file()

    assert not (frontend_export / "node_modules").exists()
    assert not (frontend_export / ".next").exists()
    assert not (frontend_export / "playwright-report").exists()
    assert not (frontend_export / "test-results").exists()
    assert (frontend_export / "package.json").is_file()
    assert (frontend_export / "pnpm-lock.yaml").is_file()
    assert (frontend_export / "src").is_dir()
    assert (frontend_export / "public").is_dir()
    assert (frontend_export / ".openapi").is_dir()
