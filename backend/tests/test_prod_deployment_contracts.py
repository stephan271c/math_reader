from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import tomllib

import pytest
from host_tool_wire import (
    DEFAULT_HOST_TOOL_READY_TIMEOUT_SECONDS,
    MINERU_BOOT_PROBE_BUDGET_SECONDS,
    MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS,
)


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
_DOCKER_BUILD_TIMEOUT_SECONDS = 480
_EMBEDDING_CONSUMERS = ("backend", "document-worker", "external-source-worker")
_PRODUCTION_COMPOSE_ROOT = REPOSITORY_ROOT / "deploy" / "compose"


def _external_network_docker_environment() -> dict[str, str]:
    if os.environ.get("ALLOW_EXTERNAL_NETWORK_TESTS") != "1":
        raise RuntimeError(
            "external-network Docker builds require ALLOW_EXTERNAL_NETWORK_TESTS=1"
        )
    return {
        name: os.environ[name]
        for name in _DOCKER_EXECUTION_ENVIRONMENT
        if name in os.environ
    }


def _render_compose(
    *overlays: str | Path,
    **environment: str,
) -> dict[str, object]:
    compose_files = [_PRODUCTION_COMPOSE_ROOT / "prod.yaml"]
    compose_files.extend(_PRODUCTION_COMPOSE_ROOT / overlay for overlay in overlays)
    compose_file_arguments = [
        argument
        for compose_file in compose_files
        for argument in ("--file", str(compose_file))
    ]
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "--project-directory",
            str(REPOSITORY_ROOT),
            "--profile",
            "glmocr",
            *compose_file_arguments,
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
            "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE": '{"device":"gpu"}',
            "MATH_READER_CONFIG_DIR": "/tmp/math-reader-config-contract",
            "MATH_READER_CONFIG_BASENAME": "config.json",
            "MATH_READER_HF_CACHE_DIR": "/tmp/math-reader-huggingface-contract",
            "MATH_READER_HOST_TOOL_SPOOL_DIR": "/tmp/math-reader-host-tools-contract",
            "MATH_READER_HOST_UID": str(os.getuid()),
            "MATH_READER_HOST_GID": str(os.getgid()),
            "MATH_READER_HOST_USERNAME": "math-reader-host",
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


def test_external_network_docker_environment_requires_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALLOW_EXTERNAL_NETWORK_TESTS", raising=False)

    with pytest.raises(RuntimeError, match="ALLOW_EXTERNAL_NETWORK_TESTS=1"):
        _external_network_docker_environment()


def test_external_network_docker_environment_is_strictly_allowlisted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALLOW_EXTERNAL_NETWORK_TESTS", "1")
    expected = {
        name: f"allowed-{name.lower()}" for name in _DOCKER_EXECUTION_ENVIRONMENT
    }
    for name, value in expected.items():
        monkeypatch.setenv(name, value)
    excluded = {
        "ALL_PROXY": "http://127.0.0.1:1",
        "AWS_SECRET_ACCESS_KEY": "credential-sentinel",
        "GITHUB_TOKEN": "credential-sentinel",
        "HTTP_PROXY": "http://127.0.0.1:1",
        "HTTPS_PROXY": "http://127.0.0.1:1",
        "LLM_API_KEY": "credential-sentinel",
        "OPENAI_API_KEY": "credential-sentinel",
    }
    for name, value in excluded.items():
        monkeypatch.setenv(name, value)

    environment = _external_network_docker_environment()

    assert environment == expected
    assert set(environment).isdisjoint(excluded)


def test_backend_build_selects_one_platform_specific_pytorch_profile() -> None:
    backend_root = REPOSITORY_ROOT / "backend"
    project = tomllib.loads((backend_root / "pyproject.toml").read_text())
    extras = project["project"]["optional-dependencies"]

    assert set(extras) >= {"cpu", "cu128", "rocm72"}
    assert project["tool"]["uv"]["conflicts"] == [
        [{"extra": "cpu"}, {"extra": "cu128"}],
        [{"extra": "cpu"}, {"extra": "rocm72"}],
        [{"extra": "cu128"}, {"extra": "rocm72"}],
    ]
    indexes = {index["name"]: index["url"] for index in project["tool"]["uv"]["index"]}
    assert indexes["pytorch-cpu"].endswith("/whl/cpu")
    assert indexes["pytorch-cu128"].endswith("/whl/cu128")
    assert indexes["pytorch-rocm72"].endswith("/whl/rocm7.2")

    dockerfile = (backend_root / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.count('--extra "$PYTORCH_VARIANT"') == 3
    assert "research" in project["dependency-groups"]
    assert dockerfile.count("--no-default-groups") == 3
    assert "--group research" not in dockerfile


@pytest.mark.toolchain
def test_base_compose_keeps_all_embedding_consumers_on_cpu() -> None:
    services = _render_compose()["services"]

    for service_name in _EMBEDDING_CONSUMERS:
        service = services[service_name]
        assert service["environment"]["EMBEDDING_DEVICE"] == "cpu"
        assert "devices" not in service
        assert "group_add" not in service
        assert "deploy" not in service


@pytest.mark.toolchain
def test_cuda_overlay_reserves_one_gpu_for_every_embedding_consumer() -> None:
    services = _render_compose(
        "embedding-nvidia.yaml",
        EMBEDDING_DEVICE="cuda",
        PYTORCH_VARIANT="cu128",
    )["services"]
    expected_reservation = [
        {
            "capabilities": ["gpu"],
            "count": 1,
            "driver": "nvidia",
        }
    ]

    for service_name in _EMBEDDING_CONSUMERS:
        service = services[service_name]
        assert service["environment"]["EMBEDDING_DEVICE"] == "cuda"
        assert service["deploy"]["resources"]["reservations"]["devices"] == (
            expected_reservation
        )


@pytest.mark.toolchain
@pytest.mark.parametrize(
    ("overlay", "kfd_gid", "dri_gid", "expected_groups"),
    [
        ("embedding-rocm.yaml", "44", "109", ["44", "109"]),
        ("embedding-rocm-single-group.yaml", "109", "109", ["109"]),
    ],
)
def test_rocm_overlays_map_devices_and_only_actual_groups_for_every_consumer(
    overlay: str,
    kfd_gid: str,
    dri_gid: str,
    expected_groups: list[str],
) -> None:
    services = _render_compose(
        overlay,
        EMBEDDING_DEVICE="cuda",
        PYTORCH_VARIANT="rocm72",
        MATH_READER_ROCM_KFD_PATH="/contract/dev/kfd",
        MATH_READER_ROCM_DRI_PATH="/contract/dev/dri",
        MATH_READER_KFD_GID=kfd_gid,
        MATH_READER_DRI_GID=dri_gid,
    )["services"]
    expected_devices = [
        {
            "source": "/contract/dev/kfd",
            "target": "/dev/kfd",
            "permissions": "rwm",
        },
        {
            "source": "/contract/dev/dri",
            "target": "/dev/dri",
            "permissions": "rwm",
        },
    ]

    for service_name in _EMBEDDING_CONSUMERS:
        service = services[service_name]
        assert service["environment"]["EMBEDDING_DEVICE"] == "cuda"
        assert service["devices"] == expected_devices
        assert service["group_add"] == expected_groups
        assert set(service["group_add"]).isdisjoint({"0", "1"})


@pytest.mark.toolchain
def test_compose_uses_isolated_runtime_builds_loopback_ports_and_matching_cors_port(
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
    assert (
        custom_services["frontend"]["environment"]["MATH_READER_INTERNAL_API_URL"]
        == "http://backend:8000"
    )
    assert "NEXT_PUBLIC_API_URL" not in custom_services["frontend"]["environment"]
    assert (
        "MATH_READER_INTERNAL_API_URL"
        not in custom_services["frontend"]["build"]["args"]
    )

    backend_context = str(REPOSITORY_ROOT / "backend")
    frontend_context = str(REPOSITORY_ROOT / "frontend")
    assert default_services["backend"]["build"] == {
        "args": {"PYTORCH_VARIANT": "cpu"},
        "context": backend_context,
        "dockerfile": "Dockerfile",
    }
    assert default_services["external-source-worker"]["build"] == {
        "args": {"PYTORCH_VARIANT": "cpu"},
        "context": backend_context,
        "dockerfile": "Dockerfile",
        "target": "external-source-worker",
    }
    assert default_services["external-source-worker"]["image"] == (
        "math-reader-external-source-worker:local"
    )
    assert default_services["external-source-worker"]["command"] == [
        "celery",
        "-A",
        "app.celery_app",
        "worker",
        "--loglevel=info",
        "--queues=math_reader.external_sources",
        "--concurrency=1",
    ]
    source_worker_environment = default_services["external-source-worker"][
        "environment"
    ]
    assert source_worker_environment["EXTERNAL_SOURCE_CORPORA_DIR"] == (
        "/app/.runtime/external_sources"
    )
    assert source_worker_environment["EXTERNAL_SOURCE_WIKIPEDIA_ZIM_PATH"] == (
        "/app/.runtime/external_sources/wikipedia-mathematics.zim"
    )
    assert default_services["migrate"]["image"] == "math-reader-backend:local"
    assert "build" not in default_services["migrate"]
    assert "worker" not in default_services
    document_worker = default_services["document-worker"]
    assert document_worker["image"] == default_services["backend"]["image"]
    assert "build" not in document_worker
    assert document_worker["command"] == [
        "celery",
        "-A",
        "app.celery_app",
        "worker",
        "--loglevel=info",
        "--queues=math_reader.ocr",
        "--concurrency=1",
    ]
    assert document_worker["environment"]["DATABASE_URL"].endswith(
        "@postgres:5432/math_reader"
    )
    assert document_worker["environment"]["SYNC_DATABASE_URL"].endswith(
        "@postgres:5432/math_reader"
    )
    assert document_worker["environment"]["REDIS_URL"] == "redis://redis:6379/0"
    assert document_worker["environment"]["CELERY_BROKER_URL"] == (
        "redis://redis:6379/0"
    )
    assert document_worker["environment"]["CELERY_WORKER_ROLE"] == "document"
    assert source_worker_environment["CELERY_WORKER_ROLE"] == "external_source"
    assert document_worker["environment"]["OCR_API_HOST"] == "ocr"
    assert document_worker["environment"]["OCR_API_PORT"] == "8080"
    assert document_worker["environment"]["HOST_TOOL_EXECUTION_MODE"] == ("agent")
    assert default_services["frontend"]["build"]["context"] == frontend_context
    assert default_services["frontend"]["build"]["dockerfile"] == "Dockerfile"

    celery_services = {
        name: service
        for name, service in default_services.items()
        if "celery" in (service.get("command") or [])
    }
    assert set(celery_services) == {"document-worker", "external-source-worker"}
    assert all(
        service["environment"]["HOST_TOOL_EXECUTION_MODE"] == "agent"
        for service in celery_services.values()
    )
    assert all(
        "HOST_TOOL_BASE_URL" not in service["environment"]
        for name, service in celery_services.items()
        if name != "document-worker"
    )


def test_frontend_frozen_install_includes_workspace_configuration() -> None:
    dockerfile = (REPOSITORY_ROOT / "frontend" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    dependency_stage = dockerfile.split(" AS deps\n", 1)[1].split("\nFROM ", 1)[0]
    before_install, _ = dependency_stage.split("pnpm install --frozen-lockfile", 1)
    copied_files = {
        source
        for line in before_install.splitlines()
        if line.startswith("COPY ")
        for source in line.split()[1:-1]
    }

    assert {"package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml"} <= copied_files
    assert "." not in copied_files, "Source changes must not invalidate installation"
    assert "--no-frozen-lockfile" not in dependency_stage


def test_frontend_deployment_requires_explicit_urls() -> None:
    dockerfile = (REPOSITORY_ROOT / "frontend" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    production_e2e_launcher = (
        REPOSITORY_ROOT / "frontend" / "scripts" / "run-production-e2e-server.sh"
    ).read_text(encoding="utf-8")

    assert "ARG NEXT_PUBLIC_API_URL\n" in dockerfile
    assert "ARG NEXT_PUBLIC_API_URL=" not in dockerfile
    assert "NEXT_PUBLIC_API_URL build argument is required" in dockerfile
    assert 'export NEXT_PUBLIC_API_URL="$api_origin"' in production_e2e_launcher
    assert (
        'export MATH_READER_INTERNAL_API_URL="$api_origin"' in production_e2e_launcher
    )


@pytest.mark.toolchain
def test_production_backend_has_no_deployment_llm_credentials() -> None:
    services = _render_compose()["services"]

    for service_name in ("backend", "document-worker", "external-source-worker"):
        environment = services[service_name]["environment"]
        assert "LLM_API_KEY" not in environment
        assert "LLM_MODEL" not in environment
        assert "LLM_PROVIDER" not in environment
        assert "LLM_BASE_URL" not in environment


@pytest.mark.toolchain
def test_production_backend_uses_the_host_ocr_config_file() -> None:
    rendered = _render_compose(
        MATH_READER_CONFIG_DIR="/tmp/math-reader-shared-config",
        MATH_READER_CONFIG_BASENAME="preference.json",
        MATH_READER_HOST_UID="1234",
        MATH_READER_HOST_GID="5678",
        MATH_READER_HOST_USERNAME="host-user",
    )
    backend = rendered["services"]["backend"]

    assert backend["user"] == "1234:5678"
    assert backend["environment"]["MATH_READER_CONFIG_PATH"] == (
        "/var/lib/math-reader/preference.json"
    )
    assert backend["environment"]["HOME"] == "/tmp/math-reader"
    assert backend["environment"]["USER"] == "host-user"
    assert backend["environment"]["LOGNAME"] == "host-user"
    assert backend["environment"]["NUMBA_CACHE_DIR"] == ("/tmp/math-reader/numba-cache")
    assert backend["environment"]["TORCHINDUCTOR_CACHE_DIR"] == (
        "/tmp/math-reader/torchinductor-cache"
    )
    assert backend["volumes"] == [
        {
            "type": "bind",
            "source": "/tmp/math-reader-shared-config",
            "target": "/var/lib/math-reader",
        },
    ]
    assert "volumes" not in rendered["services"]["migrate"]
    assert "config_data" not in rendered["volumes"]


@pytest.mark.toolchain
def test_external_source_worker_owns_corpora_volume_and_keeps_git() -> None:
    rendered = _render_compose(
        MATH_READER_CONFIG_DIR="/tmp/math-reader-shared-config",
    )
    backend_environment = rendered["services"]["backend"]["environment"]
    source_worker_environment = rendered["services"]["external-source-worker"][
        "environment"
    ]
    assert "EXTERNAL_SOURCE_CORPORA_DIR" not in backend_environment
    assert all(
        volume.get("source") != "external_source_corpora"
        for volume in rendered["services"]["backend"]["volumes"]
    )
    assert source_worker_environment["EXTERNAL_SOURCE_CORPORA_DIR"] == (
        "/app/.runtime/external_sources"
    )
    assert rendered["services"]["external-source-worker"]["volumes"] == [
        {
            "type": "volume",
            "source": "external_source_corpora",
            "target": "/app/.runtime/external_sources",
            "volume": {},
        }
    ]
    dockerfile = (REPOSITORY_ROOT / "backend" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "FROM runtime-base AS external-source-worker" in dockerfile
    assert "FROM runtime-base AS runtime" in dockerfile
    assert "command -v git >/dev/null" in dockerfile
    external_worker_command = dockerfile.split(
        "FROM runtime-base AS external-source-worker", maxsplit=1
    )[1].split("FROM runtime-base AS runtime", maxsplit=1)[0]
    assert "ENV CELERY_WORKER_ROLE=external_source" in external_worker_command
    assert '"--beat"' not in external_worker_command
    assert '"--queues=math_reader.external_sources"' in external_worker_command
    assert '"--concurrency=1"' in external_worker_command


def test_ocr_healthcheck_uses_an_executable_available_in_the_runtime_image() -> None:
    ocr_healthcheck = _render_compose()["services"]["ocr"]["healthcheck"]

    assert ocr_healthcheck["test"] == [
        "CMD",
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "http://localhost:8080/health",
    ]


@pytest.mark.toolchain
def test_glm_ocr_is_published_only_on_configured_host_loopback_port() -> None:
    default_ocr = _render_compose()["services"]["ocr"]
    custom_ocr = _render_compose(OCR_API_PORT="8181")["services"]["ocr"]

    assert _published_port(default_ocr) == ("127.0.0.1", "8080")
    assert _published_port(custom_ocr) == ("127.0.0.1", "8181")


@pytest.mark.toolchain
def test_ocr_reuses_the_host_huggingface_cache() -> None:
    rendered = _render_compose(
        MATH_READER_HF_CACHE_DIR="/tmp/math-reader-shared-huggingface",
    )
    ocr = rendered["services"]["ocr"]

    huggingface_mount = ocr["volumes"][0]
    assert {key: huggingface_mount[key] for key in ("type", "source", "target")} == {
        "type": "bind",
        "source": "/tmp/math-reader-shared-huggingface",
        "target": "/root/.cache/huggingface",
    }


@pytest.mark.toolchain
def test_ocr_warmup_does_not_block_the_application_startup() -> None:
    services = _render_compose()["services"]

    assert "ocr" not in services["backend"]["depends_on"]
    assert "ocr" not in services["frontend"]["depends_on"]


def test_prod_launcher_owns_one_compose_document_worker_for_both_providers() -> None:
    source = (REPOSITORY_ROOT / "scripts" / "prod.sh").read_text(encoding="utf-8")

    assert "transition_legacy_host_worker\n" in source
    assert "MATH_READER_HOST_TOOL_BASE_URL" in source
    assert "MATH_READER_HOST_TOOL_MINERU_PATH" in source
    assert "host.docker.internal:8765" in source
    assert 'if [[ "$provider" == "mineru" ]]; then\n    compose_all stop ocr' in source

    services = _render_compose()["services"]
    assert (
        "MATH_READER_HOST_TOOL_MINERU_PATH"
        not in services["document-worker"]["environment"]
    )
    consumers = [
        name
        for name, service in services.items()
        if any(
            argument == "math_reader.ocr" or argument.endswith("=math_reader.ocr")
            for argument in (service.get("command") or [])
        )
    ]
    assert consumers == ["document-worker"]


@pytest.mark.toolchain
def test_document_worker_mounts_only_private_host_tool_spool_and_cache() -> None:
    worker = _render_compose(
        MATH_READER_HOST_TOOL_BASE_URL="http://host.docker.internal:8765",
        MATH_READER_HOST_TOOL_TOKEN="test-capability",
    )["services"]["document-worker"]

    assert worker["environment"]["HOST_TOOL_BASE_URL"] == (
        "http://host.docker.internal:8765"
    )
    assert worker["environment"]["HOST_TOOL_TOKEN"] == "test-capability"
    assert worker["environment"]["HOST_TOOL_SPOOL_ROOT"] == (
        "/var/lib/math-reader-host-tools"
    )
    assert worker["extra_hosts"] == ["host.docker.internal=host-gateway"]
    mounts = {volume["target"]: volume["source"] for volume in worker["volumes"]}
    assert mounts == {
        "/var/cache/math-reader/huggingface": ("/tmp/math-reader-huggingface-contract"),
        "/var/lib/math-reader": "/tmp/math-reader-config-contract",
        "/var/lib/math-reader-host-tools": "/tmp/math-reader-host-tools-contract",
    }
    assert worker["environment"]["HF_HOME"] == "/var/cache/math-reader/huggingface"
    # Mount-parent creation runs as root, even within the writable /tmp tmpfs.
    # HOME must remain absent until the runtime UID creates its own cache dirs.
    home = Path(worker["environment"]["HOME"])
    assert all(not Path(target).is_relative_to(home) for target in mounts)


@pytest.mark.toolchain
def test_document_worker_environment_configures_the_host_tool_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import Settings

    environment = _render_compose(
        MATH_READER_HOST_TOOL_BASE_URL="http://host.docker.internal:8765",
        MATH_READER_HOST_TOOL_TOKEN="test-capability",
    )["services"]["document-worker"]["environment"]
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    settings = Settings(_env_file=None)
    assert settings.host_tool_execution_mode == "agent"
    assert settings.host_tool_base_url == "http://host.docker.internal:8765"
    assert settings.host_tool_token is not None
    assert settings.host_tool_token.get_secret_value() == "test-capability"
    assert settings.host_tool_spool_root == Path("/var/lib/math-reader-host-tools")


def test_prod_launcher_removes_only_the_obsolete_project_worker() -> None:
    source = (REPOSITORY_ROOT / "scripts" / "prod.sh").read_text(encoding="utf-8")

    project_constant = 'PRODUCTION_COMPOSE_PROJECT_NAME="math-reader-prod"'
    project_argument = '--project-name "$PRODUCTION_COMPOSE_PROJECT_NAME"'
    project_filter = "label=com.docker.compose.project=$PRODUCTION_COMPOSE_PROJECT_NAME"
    assert source.count(project_constant) == 1
    assert source.count(project_argument) == 3
    assert source.count(project_filter) == 1
    assert "label=com.docker.compose.service=worker" in source
    assert "label=com.docker.compose.service=external-source-worker" not in source
    assert "label=com.docker.compose.service=document-worker" not in source
    assert "docker container rm --force --" in source
    assert source.count("remove_obsolete_worker_container\n") == 2


@pytest.mark.toolchain
def test_production_volumes_keep_fixed_names_despite_ambient_project() -> None:
    volumes = _render_compose(COMPOSE_PROJECT_NAME="ambient-project")["volumes"]

    assert {volume_name: volume["name"] for volume_name, volume in volumes.items()} == {
        "external_source_corpora": "math-reader-prod-external-source-corpora",
        "glmocr_vllm_cache": "math-reader-prod-glmocr-vllm-cache",
        "postgres_data": "math-reader-prod-postgres",
        "redis_data": "math-reader-prod-redis",
    }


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
    assert not (backend_export / "research_pipeline").exists()
    assert not (backend_export / "doc_processing" / "research_pipeline").exists()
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
    assert (frontend_export / "pnpm-workspace.yaml").is_file()
    assert (frontend_export / "src").is_dir()
    assert (frontend_export / "public").is_dir()
    assert (frontend_export / ".openapi").is_dir()


@pytest.mark.network
@pytest.mark.timeout(600)
def test_frontend_runtime_image_uses_standalone_artifact_and_embeds_api_url() -> None:
    sentinel_url = "https://api.contract.invalid:9443/frontend-image-boundary"
    internal_url = "http://backend:8000"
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
            env=_external_network_docker_environment(),
            timeout=_DOCKER_BUILD_TIMEOUT_SECONDS,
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
            [
                "docker",
                "run",
                "--detach",
                "--name",
                container,
                "--env",
                f"MATH_READER_INTERNAL_API_URL={internal_url}",
                image,
            ],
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
const internalUrl = "http://backend:8000";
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
  process.exit(served && html.includes("Math Reader") && !html.includes(internalUrl) ? 0 : 3);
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
                        f"! grep -R -F '{internal_url}' /app/.next/static",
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


def test_host_tool_agent_packages_shared_wire_and_starts_without_backend_deps() -> None:
    dockerfile = (REPOSITORY_ROOT / "backend" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "COPY host_tool_wire ./host_tool_wire" in dockerfile
    assert "/src/host_tool_wire /app/host_tool_wire" in dockerfile
    entry = REPOSITORY_ROOT / "scripts" / "host_tool_agent.py"
    agent_package = REPOSITORY_ROOT / "scripts" / "host_tool_agent"
    assert {
        "__init__.py",
        "http.py",
        "process.py",
        "spool.py",
        "tools.py",
        "types.py",
    } <= {path.name for path in agent_package.glob("*.py")}
    assert len(entry.read_text(encoding="utf-8").splitlines()) < 200
    assert (
        0 < MINERU_BOOT_PROBE_BUDGET_SECONDS < DEFAULT_HOST_TOOL_READY_TIMEOUT_SECONDS
    )
    assert (
        0
        < MINERU_BOOT_PROBE_SETTLEMENT_RESERVE_SECONDS
        < MINERU_BOOT_PROBE_BUDGET_SECONDS / 3
    )
    completed = subprocess.run(
        ["python3", "-S", str(entry), "--help"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert completed.returncode == 0
    assert "optional host-tool agent" in completed.stdout

    import_probe = subprocess.run(
        [
            "python3",
            "-S",
            "-c",
            (
                "import runpy,sys;"
                f"sys.path.insert(0,{str(entry.parent)!r});"
                f"runpy.run_path({str(entry)!r}, run_name='host_tool_import_probe');"
                "print(','.join(sorted(name for name in sys.modules "
                "if name == 'app' or name.startswith('app.') "
                "or name in {'fastapi','pydantic','sqlalchemy','celery'})))"
            ),
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert import_probe.returncode == 0, import_probe.stderr
    assert import_probe.stdout.strip() == ""
