from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import pytest


REPOSITORY_ROOT = Path(__file__).parents[2]
_DOCKER_EXECUTION_ENVIRONMENT = (
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
    "DOCKER_HOST",
    "HOME",
    "PATH",
    "SSH_AUTH_SOCK",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
)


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
            **{
                name: os.environ[name]
                for name in _DOCKER_EXECUTION_ENVIRONMENT
                if name in os.environ
            },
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
def test_compose_uses_loopback_ports_scoped_contexts_and_matching_cors_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND_PORT", "8999")
    monkeypatch.setenv("FRONTEND_PORT", "3999")
    monkeypatch.setenv("NEXT_PUBLIC_API_URL", "https://ambient.invalid")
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


@pytest.mark.toolchain
def test_frontend_runtime_image_uses_standalone_artifact_and_embeds_api_url() -> None:
    sentinel_url = "https://api.contract.invalid:9443/frontend-image-boundary"
    image = f"math-reader-frontend-contract:{os.getpid()}"
    container = f"math-reader-frontend-contract-{os.getpid()}"
    try:
        subprocess.run(
            [
                "docker",
                "build",
                "--file",
                str(REPOSITORY_ROOT / "frontend" / "Dockerfile"),
                "--build-arg",
                f"NEXT_PUBLIC_API_URL={sentinel_url}",
                "--tag",
                image,
                str(REPOSITORY_ROOT / "frontend"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "grep",
                image,
                "-R",
                "-F",
                sentinel_url,
                "/app/.next/static",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        subprocess.run(
            ["docker", "run", "--detach", "--name", container, image],
            capture_output=True,
            check=True,
            text=True,
        )
        runtime_smoke = r"""
const fs = require("fs");
const path = require("path");
function firstFile(directory) {
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    const candidate = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      const nested = firstFile(candidate);
      if (nested) return nested;
    } else {
      return candidate;
    }
  }
  return null;
}
const staticRoot = "/app/.next/static";
const staticFile = firstFile(staticRoot);
if (!staticFile) process.exit(2);
const staticUrl = "/_next/static/" + path.relative(staticRoot, staticFile).split(path.sep).join("/");
Promise.all([
  fetch("http://127.0.0.1:3000/"),
  fetch("http://127.0.0.1:3000/new_favicon.png"),
  fetch("http://127.0.0.1:3000" + staticUrl),
]).then(async ([root, ...assets]) => {
  const html = await root.text();
  const served = root.ok && assets.every((response) => response.ok);
  process.exit(served && html.includes("Math Reader") ? 0 : 3);
})
  .catch(() => process.exit(4));
"""
        for _attempt in range(30):
            readiness = subprocess.run(
                ["docker", "exec", container, "node", "-e", runtime_smoke],
                capture_output=True,
                check=False,
                text=True,
            )
            if readiness.returncode == 0:
                break
            time.sleep(1)
        else:
            logs = subprocess.run(
                ["docker", "logs", container],
                capture_output=True,
                check=False,
                text=True,
            )
            pytest.fail(
                "standalone frontend did not serve the application and assets:\n"
                f"{logs.stderr}"
            )

        subprocess.run(
            [
                "docker",
                "exec",
                container,
                "sh",
                "-c",
                " && ".join(
                    (
                        "test -f /app/server.js",
                        "test ! -e /app/src",
                        "test ! -e /app/tests",
                        "test ! -e /app/node_modules/@playwright",
                        "test ! -e /app/node_modules/eslint",
                        "test ! -e /root/.cache/ms-playwright",
                    )
                ),
            ],
            capture_output=True,
            check=True,
            text=True,
        )
    finally:
        subprocess.run(
            ["docker", "rm", "--force", container],
            capture_output=True,
            check=False,
            text=True,
        )
        subprocess.run(
            ["docker", "image", "rm", "--force", image],
            capture_output=True,
            check=False,
            text=True,
        )
