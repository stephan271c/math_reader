from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest


BACKEND_ROOT = Path(__file__).parents[1]
REPOSITORY_ROOT = BACKEND_ROOT.parent
LAUNCH_UP_SUFFIX = " up --no-build -d"


@pytest.fixture
def launcher(tmp_path: Path):
    root = tmp_path / "checkout"
    scripts = root / "scripts"
    backend = root / "backend"
    fake_bin = root / "fake-bin"
    scripts.mkdir(parents=True)
    backend.mkdir()
    fake_bin.mkdir()
    shutil.copy2(REPOSITORY_ROOT / "scripts" / "prod.sh", scripts / "prod.sh")
    shutil.copy2(
        REPOSITORY_ROOT / "scripts" / "host_tool_process_ownership.py",
        scripts / "host_tool_process_ownership.py",
    )
    shutil.copytree(
        REPOSITORY_ROOT / "backend" / "host_tool_wire",
        backend / "host_tool_wire",
    )
    compose = root / "deploy" / "compose"
    compose.mkdir(parents=True)
    (compose / "prod.yaml").write_text("services: {}\n", encoding="utf-8")
    (backend / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (backend / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

    config = root / "home" / ".config" / "math_reader" / "config.json"
    config.parent.mkdir(parents=True)
    events = root / "events.log"
    rocm_records = root / "rocm-records.log"
    worker_records = root / "worker-records.jsonl"

    docker = fake_bin / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf 'docker profiles=%s %s\n' "${COMPOSE_PROFILES-}" "$*" >>"$FAKE_EVENTS_LOG"
if [[ -n "${MATH_READER_KFD_GID:-}" ]]; then
  printf '%s\t%s\t%s\t%s\n' \
    "$MATH_READER_KFD_GID" "$MATH_READER_DRI_GID" \
    "$MATH_READER_ROCM_KFD_PATH" "$MATH_READER_ROCM_DRI_PATH" \
    >>"$FAKE_ROCM_RECORDS"
fi

if [[ "$1" == "build" ]]; then
  exit 0
fi

if [[ "$1" == "run" ]]; then
  for argument in "$@"; do
    if [[ "$argument" == "app.settings.application_preferences_launcher" ]]; then
      PYTHONPATH="$REAL_BACKEND_ROOT" exec "$REAL_PYTHON" -m app.settings.application_preferences_launcher
    fi
  done
  if [[ "$*" == *" python -c "* ]]; then
    exec "$REAL_PYTHON" -c "${!#}"
  fi
fi

if [[ "$1" == "container" ]]; then
  if [[ "$2" == "ls" ]]; then
    [[ "$*" == *"label=com.docker.compose.project=math-reader-prod"* ]]
    [[ "$*" == *"label=com.docker.compose.service=worker"* ]]
    if [[ "${FAKE_CONTAINER_LS_STATUS:-0}" -ne 0 ]]; then
      printf 'container discovery failed\n' >&2
      exit "$FAKE_CONTAINER_LS_STATUS"
    fi
    if [[ -n "${FAKE_CONTAINER_LS_OUTPUT:-}" ]]; then
      printf '%s\n' "$FAKE_CONTAINER_LS_OUTPUT"
    elif [[ -n "${FAKE_OBSOLETE_WORKER_ID:-}" ]]; then
      printf '%s\n' "$FAKE_OBSOLETE_WORKER_ID"
    fi
    exit 0
  fi
  if [[ "$2" == "rm" ]]; then
    [[ "$*" == *"--force -- ${FAKE_OBSOLETE_WORKER_ID}"* ]]
    exit "${FAKE_CONTAINER_RM_STATUS:-0}"
  fi
fi

if [[ "$1" == "compose" ]]; then
  [[ "$*" == *"--project-name math-reader-prod"* ]]
  [[ "$MATH_READER_CONFIG_DIR/$MATH_READER_CONFIG_BASENAME" == "$FAKE_CONFIG_FILE" ]]
  [[ "$MATH_READER_HF_CACHE_DIR" == "$FAKE_HF_CACHE_DIR" ]]
  [[ "$MATH_READER_HOST_UID" == "$(id -u)" ]]
  [[ "$MATH_READER_HOST_GID" == "$(id -g)" ]]
  [[ "$MATH_READER_HOST_USERNAME" == "$(id -un)" ]]
  if [[ "$*" == *" stop ocr" && "${FAKE_COMPOSE_STOP_STATUS:-0}" -ne 0 ]]; then
    printf 'compose stop failed\n' >&2
    exit "$FAKE_COMPOSE_STOP_STATUS"
  fi
  if [[ "$*" == *" up --no-build -d" ]]; then
    if [[ "${FAKE_EXPECT_HOST_AGENT:-0}" == "1" ]]; then
      [[ "$MATH_READER_HOST_TOOL_BASE_URL" == "http://host.docker.internal:8765" ]]
      [[ "$MATH_READER_HOST_TOOL_TOKEN" =~ ^[0-9a-f]{64}$ ]]
      [[ "$MATH_READER_HOST_TOOL_SPOOL_ROOT" == "/var/lib/math-reader-host-tools" ]]
    fi
    if [[ "${FAKE_EXPECT_NO_HOST_AGENT:-0}" == "1" ]]; then
      [[ -z "$MATH_READER_HOST_TOOL_BASE_URL" ]]
      [[ -z "$MATH_READER_HOST_TOOL_TOKEN" ]]
    fi
    printf 'compose-launched\n'
    if [[ "${FAKE_COMPOSE_LAUNCH_STATUS:-0}" -ne 0 ]]; then
      printf 'compose launch failed\n' >&2
      exit "$FAKE_COMPOSE_LAUNCH_STATUS"
    fi
    exit 0
  fi
  exit 0
fi

printf 'unexpected fake docker command: %s\n' "$*" >&2
exit 2
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)

    uv = fake_bin / "uv"
    uv.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${FAKE_WORKER_EXIT_STATUS:-0}" -ne 0 ]]; then
  printf 'simulated worker startup failure\n' >&2
  exit "$FAKE_WORKER_EXIT_STATUS"
fi
"$REAL_PYTHON" -c '
import json, os, sys
record = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "preference": os.environ["MATH_READER_OCR_BOOT_PREFERENCE"],
    "environment": {
        name: os.environ[name]
        for name in (
            "DATABASE_URL", "SYNC_DATABASE_URL", "REDIS_URL",
            "CELERY_BROKER_URL", "OCR_ENABLED", "OCR_MANAGE_CONTAINER",
            "OCR_API_HOST", "OCR_API_PORT",
            "EMBEDDING_DEVICE", "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE",
        )
    },
}
with open(os.environ["FAKE_WORKER_RECORDS"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(record) + "\\n")
with open(os.environ["FAKE_EVENTS_LOG"], "a", encoding="utf-8") as stream:
    stream.write("worker-start\\n")
' "$@"
trap 'printf "worker-term\\n" >>"$FAKE_EVENTS_LOG"; exit 0' TERM INT
while true; do
  sleep 0.1 &
  wait $! || true
done
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)

    stat = fake_bin / "stat"
    stat.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" -eq 3 && "$1" == "-c" && "$2" == "%g" ]]; then
  if [[ "$3" == "${FAKE_STAT_FAIL_PATH:-}" ]]; then
    exit 1
  fi
  if [[ "$3" == "${MATH_READER_ROCM_KFD_PATH:-}" && -n "${FAKE_KFD_GID:-}" ]]; then
    printf '%s\n' "$FAKE_KFD_GID"
    exit 0
  fi
  if [[ "$3" == "${FAKE_DRI_DEVICE_PATH:-}" && -n "${FAKE_DRI_GID:-}" ]]; then
    printf '%s\n' "$FAKE_DRI_GID"
    exit 0
  fi
fi
exec "$REAL_STAT" "$@"
""",
        encoding="utf-8",
    )
    stat.chmod(0o755)

    environment = {
        **os.environ,
        "FAKE_CONFIG_FILE": str(config),
        "FAKE_EVENTS_LOG": str(events),
        "FAKE_HF_CACHE_DIR": str(root / "home" / ".cache" / "huggingface"),
        "FAKE_ROCM_RECORDS": str(rocm_records),
        "FAKE_WORKER_RECORDS": str(worker_records),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "REAL_BACKEND_ROOT": str(BACKEND_ROOT),
        "REAL_PYTHON": sys.executable,
        "REAL_STAT": shutil.which("stat", path=os.defpath) or "/usr/bin/stat",
        "HOME": str(root / "home"),
        "MATH_READER_PYTORCH_VARIANT": "cpu",
    }
    environment.pop("MATH_READER_CONFIG_PATH", None)
    environment.pop("XDG_CONFIG_HOME", None)
    yield root, config, events, worker_records, environment

    for pid_file in (
        root / ".runtime" / "prod-worker.pid",
        root / ".runtime" / "host-tool-agent.pid",
    ):
        if pid_file.exists():
            raw_record = pid_file.read_text(encoding="utf-8")
            try:
                pid = int(json.loads(raw_record)["pid"])
            except (json.JSONDecodeError, KeyError, TypeError):
                try:
                    pid = int(raw_record)
                except ValueError:
                    continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _run(
    root: Path,
    environment: dict[str, str],
    command: str,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(root / "scripts" / "prod.sh"), command, *arguments],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _write_preference(
    config: Path,
    preference: dict[str, object],
    *,
    embedding_device: str = "gpu",
) -> None:
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ocr": preference,
                "vector_embeddings": {"device": embedding_device},
            }
        ),
        encoding="utf-8",
    )


def _events(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _rocm_records(root: Path) -> set[tuple[str, str, str, str]]:
    path = root / "rocm-records.log"
    if not path.exists():
        return set()
    records: set[tuple[str, str, str, str]] = set()
    for line in path.read_text().splitlines():
        kfd_gid, dri_gid, kfd_path, dri_path = line.split("\t")
        records.add((kfd_gid, dri_gid, kfd_path, dri_path))
    return records


def _wait_for_path(path: Path) -> None:
    for _ in range(100):
        if path.exists() and path.stat().st_size:
            return
        time.sleep(0.01)
    raise AssertionError(f"Timed out waiting for {path}")


def _start_orphaned_legacy_worker(pid_path: Path, *, ignore_term: bool) -> int:
    handler = "signal.SIG_IGN" if ignore_term else "lambda *_: sys.exit(0)"
    celery = pid_path.parents[1] / "backend" / ".venv" / "bin" / "celery"
    celery.parent.mkdir(parents=True, exist_ok=True)
    celery.write_text(
        f"""#!{sys.executable}
import os
from pathlib import Path
import signal
import sys
import time

if os.fork():
    raise SystemExit(0)
os.setsid()
Path(os.environ["LEGACY_PID_PATH"]).write_text(str(os.getpid()), encoding="utf-8")
signal.signal(signal.SIGTERM, {handler})
while True:
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    celery.chmod(0o755)
    subprocess.run(
        [
            str(celery),
            "-A",
            "app.celery_app",
            "worker",
            "--queues=math_reader.ocr",
        ],
        check=True,
        start_new_session=True,
        cwd=pid_path.parents[1] / "backend",
        env={**os.environ, "LEGACY_PID_PATH": str(pid_path)},
    )
    _wait_for_path(pid_path)
    return int(pid_path.read_text(encoding="utf-8"))


def _start_legacy_shaped_process(
    backend: Path, *, executable: Path | None = None
) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            "celery",
            "-c",
            "import time; time.sleep(30)",
            "-A",
            "app.celery_app",
            "worker",
            "--queues=math_reader.ocr",
        ],
        executable=executable or sys.executable,
        cwd=backend,
    )


def _agent_ownership_record(
    root: Path, process: subprocess.Popen[bytes]
) -> dict[str, object]:
    stat_line = (Path("/proc") / str(process.pid) / "stat").read_text(encoding="ascii")
    fields_after_command = stat_line[stat_line.rfind(")") + 2 :].split()
    return {
        "version": 1,
        "pid": process.pid,
        "start_token": fields_after_command[19],
        "executable": str((Path("/proc") / str(process.pid) / "exe").resolve()),
        "script": str(root / "scripts" / "host_tool_agent.py"),
        "cwd": str(root),
    }


def test_fresh_up_needs_no_env_file_and_defaults_to_glmocr(launcher) -> None:
    root, _config, events, worker_records, environment = launcher
    environment["COMPOSE_PROJECT_NAME"] = "ambient-project"

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not (root / ".env").exists()
    assert (root / "home" / ".cache" / "huggingface").is_dir()
    assert (root / ".runtime" / "host-tool-jobs").stat().st_mode & 0o777 == 0o700
    assert not worker_records.exists()
    assert not (root / ".runtime" / "prod-worker.pid").exists()
    assert "OCR mode: glmocr" in result.stdout
    assert "Vector embedding runtime: cpu (mode: gpu, device: cpu)." in result.stdout
    launches = [
        event for event in _events(events) if " compose " in event and " up " in event
    ]
    assert len(launches) == 1
    compose_events = [event for event in _events(events) if " compose " in event]
    assert compose_events
    assert all("--project-name math-reader-prod" in event for event in compose_events)
    assert all("ambient-project" not in event for event in compose_events)
    assert launches[0].startswith(
        "docker profiles=glmocr compose --env-file /dev/null "
    )
    assert f"--project-directory {root}" in launches[0]
    assert f"-f {root / 'deploy' / 'compose' / 'prod.yaml'}" in launches[0]
    assert result.stdout.index("compose-launched") < result.stdout.index("Started:")
    recorded = _events(events)
    assert not any(event == "worker-start" for event in recorded)
    assert "Started: http://localhost:3000" in result.stdout
    assert "Services may still be initializing" in result.stdout
    assert "GLM-OCR can continue warming in the background" in result.stdout


def test_glmocr_needs_no_host_uv_or_backend_environment(launcher) -> None:
    root, _config, events, worker_records, environment = launcher
    (root / "fake-bin" / "uv").unlink()
    (root / "backend" / "pyproject.toml").unlink()

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


def test_up_removes_obsolete_project_worker_before_starting_compose_worker(
    launcher,
) -> None:
    root, _config, events, worker_records, environment = launcher
    obsolete_worker_id = "abcdef123456"
    environment["FAKE_OBSOLETE_WORKER_ID"] = obsolete_worker_id

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    recorded = _events(events)
    remove_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(f" container rm --force -- {obsolete_worker_id}")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(LAUNCH_UP_SUFFIX)
    )
    assert remove_index < up_index
    assert not worker_records.exists()


def test_obsolete_worker_discovery_failure_aborts_before_removal_or_startup(
    launcher,
) -> None:
    root, _config, events, worker_records, environment = launcher
    environment["FAKE_CONTAINER_LS_STATUS"] = "29"

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "Could not discover obsolete Compose worker containers" in result.stderr
    recorded = _events(events)
    assert any(" container ls " in event for event in recorded)
    assert not any(" container rm " in event for event in recorded)
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in recorded)
    assert not worker_records.exists()


def test_obsolete_worker_cleanup_ignores_malformed_and_current_service_ids(
    launcher,
) -> None:
    root, _config, events, worker_records, environment = launcher
    obsolete_worker_id = "abcdef123456"
    external_source_worker_id = "111111111111"
    document_worker_id = "222222222222"
    environment.update(
        {
            "FAKE_OBSOLETE_WORKER_ID": obsolete_worker_id,
            "FAKE_CONTAINER_LS_OUTPUT": "\n".join(
                (
                    "not-a-container-id",
                    "abc123",
                    "ABCDEF123456",
                    "abcdef1234567",
                    f"external-source-worker:{external_source_worker_id}",
                    f"document-worker:{document_worker_id}",
                    obsolete_worker_id,
                )
            ),
        }
    )

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    remove_events = [event for event in _events(events) if " container rm " in event]
    assert len(remove_events) == 1
    assert remove_events[0].endswith(f" container rm --force -- {obsolete_worker_id}")
    assert external_source_worker_id not in remove_events[0]
    assert document_worker_id not in remove_events[0]


@pytest.mark.parametrize(
    ("command", "arguments"),
    [
        ("down", ()),
        ("logs", ("--tail", "5")),
        ("ps", ("--all",)),
        ("config", ("--services",)),
    ],
)
def test_ambient_compose_project_cannot_change_forwarded_launcher_commands(
    launcher,
    command: str,
    arguments: tuple[str, ...],
) -> None:
    root, _config, events, _worker_records, environment = launcher
    environment["COMPOSE_PROJECT_NAME"] = "ambient-project"

    result = _run(root, environment, command, *arguments)

    assert result.returncode == 0, result.stderr
    compose_events = [event for event in _events(events) if " compose " in event]
    assert compose_events
    assert all("--project-name math-reader-prod" in event for event in compose_events)
    assert all("ambient-project" not in event for event in compose_events)


def test_compose_launch_failure_preserves_status_without_claiming_started(
    launcher,
) -> None:
    root, _config, events, _worker_records, environment = launcher
    environment["FAKE_COMPOSE_LAUNCH_STATUS"] = "23"

    result = _run(root, environment, "up")

    assert result.returncode == 23
    assert "compose launch failed" in result.stderr
    assert "Started:" not in result.stdout
    launches = [
        event for event in _events(events) if " compose " in event and " up " in event
    ]
    assert len(launches) == 1
    assert launches[0].startswith(
        "docker profiles=glmocr compose --env-file /dev/null "
    )


def test_mineru_up_uses_compose_worker_when_host_agent_is_unavailable(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    executable = "/opt/mineru/bin/mineru"
    _write_preference(
        config,
        {"provider": "mineru", "mineru_path": executable},
    )
    environment["COMPOSE_PROFILES"] = "glmocr"

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert "continuing without MinerU/TeX execution" in result.stderr
    recorded = _events(events)
    stop_index = next(
        index for index, event in enumerate(recorded) if event.endswith(" stop ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(LAUNCH_UP_SUFFIX)
    )
    assert stop_index < up_index
    assert (
        sum(
            event.endswith(" build backend external-source-worker")
            for event in recorded
        )
        == 1
    )
    assert sum(event.endswith(" build postgres frontend") for event in recorded) == 1
    assert not any(event.endswith(" build postgres frontend ocr") for event in recorded)
    assert any(
        event.startswith("docker profiles= compose ")
        and event.endswith(" build postgres frontend")
        for event in recorded
    )
    assert any(
        event.startswith("docker profiles= compose ")
        and event.endswith(LAUNCH_UP_SUFFIX)
        for event in recorded
    )
    assert not (root / ".runtime" / "prod-worker.pid").exists()


def test_mineru_optional_host_agent_lifecycle_is_separate_from_compose_worker(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    mineru_root = root / "MinerU installation"
    mineru = mineru_root / ".venv" / "bin" / "mineru"
    mineru.parent.mkdir(parents=True)
    mineru.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    mineru.chmod(0o755)
    _write_preference(
        config,
        {"provider": "mineru", "mineru_path": str(mineru_root)},
    )
    agent_entrypoint = root / "scripts" / "host_tool_agent.py"
    shutil.copy2(REPOSITORY_ROOT / "scripts" / "host_tool_agent.py", agent_entrypoint)
    shutil.copytree(
        REPOSITORY_ROOT / "scripts" / "host_tool_agent",
        root / "scripts" / "host_tool_agent",
    )
    wire_path = root / "backend" / "host_tool_wire" / "__init__.py"
    wire_source = wire_path.read_text(encoding="utf-8")
    for original, replacement in (
        ("PROTOCOL_VERSION = 1", "PROTOCOL_VERSION = 7"),
        ('AUTH_HEADER = "Authorization"', 'AUTH_HEADER = "X-Math-Reader-Test"'),
        ('HEALTH_PATH = "/v1/health"', 'HEALTH_PATH = "/v7/readiness"'),
    ):
        assert original in wire_source
        wire_source = wire_source.replace(original, replacement)
    wire_path.write_text(wire_source, encoding="utf-8")
    python3 = root / "fake-bin" / "python3"
    python3.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == *"host_tool_agent.py" ]]; then
  [[ "$MATH_READER_HOST_TOOL_BIND" == "0.0.0.0" ]]
  [[ "$MATH_READER_HOST_TOOL_PORT" == "8765" ]]
  [[ "$MATH_READER_HOST_TOOL_SPOOL_ROOT" == "$FAKE_HOST_TOOL_SPOOL" ]]
  [[ "$MATH_READER_HOST_TOOL_MINERU_PATH" == "$FAKE_EXPECT_MINERU_PATH" ]]
  sleep "${FAKE_HOST_AGENT_READY_DELAY:-0}"
fi
exec "$REAL_PYTHON" "$@"
""",
        encoding="utf-8",
    )
    python3.chmod(0o755)
    environment.update(
        {
            "FAKE_EXPECT_HOST_AGENT": "1",
            "FAKE_HOST_TOOL_SPOOL": str(root / ".runtime" / "host-tool-jobs"),
            "FAKE_EXPECT_MINERU_PATH": str(mineru_root),
            "FAKE_HOST_AGENT_READY_DELAY": "0.35",
        }
    )

    started_at = time.monotonic()
    started = _run(root, environment, "up")
    elapsed = time.monotonic() - started_at

    assert started.returncode == 0, started.stderr
    assert elapsed >= 0.3
    assert (root / ".runtime" / "host-tool-agent.pid").exists()
    assert not worker_records.exists()

    stopped = _run(root, environment, "down")

    assert stopped.returncode == 0, stopped.stderr
    assert not (root / ".runtime" / "host-tool-agent.pid").exists()


def test_failed_host_agent_readiness_degrades_without_blocking_compose(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    agent_entrypoint = root / "scripts" / "host_tool_agent.py"
    agent_entrypoint.write_text("# never reached by fake python3\n", encoding="utf-8")
    python3 = root / "fake-bin" / "python3"
    python3.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == *"host_tool_agent.py" ]]; then
  trap 'exit 0' TERM INT
  while true; do
    sleep 0.05 &
    wait $! || true
  done
fi
exec "$REAL_PYTHON" "$@"
""",
        encoding="utf-8",
    )
    python3.chmod(0o755)
    environment["MATH_READER_HOST_TOOL_READY_TIMEOUT_SECONDS"] = "0.3"
    environment["FAKE_EXPECT_NO_HOST_AGENT"] = "1"

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert "failed its readiness check" in result.stderr
    assert not (root / ".runtime" / "host-tool-agent.pid").exists()
    assert not worker_records.exists()
    assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


def test_detected_cuda_profile_reaches_compose_worker(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    nvidia_smi = root / "fake-bin" / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf 'GPU 0: test\\n'\n", encoding="utf-8"
    )
    nvidia_smi.chmod(0o755)
    environment.pop("MATH_READER_PYTORCH_VARIANT")

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert "Vector embedding runtime: cu128 (mode: gpu, device: cuda)." in result.stdout
    assert any(
        "deploy/compose/embedding-nvidia.yaml" in event
        and event.endswith(LAUNCH_UP_SUFFIX)
        for event in _events(events)
    )


def test_cpu_preference_keeps_detected_cuda_build_off_the_gpu(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(
        config,
        {"provider": "mineru", "mineru_path": None},
        embedding_device="cpu",
    )
    nvidia_smi = root / "fake-bin" / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf 'GPU 0: test\\n'\n", encoding="utf-8"
    )
    nvidia_smi.chmod(0o755)
    environment.pop("MATH_READER_PYTORCH_VARIANT")

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert "Vector embedding runtime: cu128 (mode: cpu, device: cpu)." in result.stdout
    assert not any(
        "deploy/compose/embedding-nvidia.yaml" in event
        and event.endswith(LAUNCH_UP_SUFFIX)
        for event in _events(events)
    )


@pytest.mark.parametrize(
    ("requested", "kfd_gid", "dri_gid", "dri_node", "overlay"),
    [
        (None, "44", "109", "card0", "embedding-rocm.yaml"),
        ("rocm72", "44", "109", "renderD128", "embedding-rocm.yaml"),
        (
            None,
            "109",
            "109",
            "renderD128",
            "embedding-rocm-single-group.yaml",
        ),
        (
            "rocm72",
            "109",
            "109",
            "card0",
            "embedding-rocm-single-group.yaml",
        ),
    ],
)
def test_rocm_uses_actual_distinct_or_shared_device_groups(
    launcher,
    requested: str | None,
    kfd_gid: str,
    dri_gid: str,
    dri_node: str,
    overlay: str,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    nvidia_smi = root / "fake-bin" / "nvidia-smi"
    nvidia_smi.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)
    kfd = root / "fake-dev" / "kfd"
    dri = root / "fake-dev" / "dri"
    dri.mkdir(parents=True)
    kfd.touch()
    selected_dri_device = dri / dri_node
    selected_dri_device.touch()
    if requested is None:
        environment.pop("MATH_READER_PYTORCH_VARIANT")
    else:
        environment["MATH_READER_PYTORCH_VARIANT"] = requested
    environment["MATH_READER_ROCM_KFD_PATH"] = str(kfd)
    environment["MATH_READER_ROCM_DRI_PATH"] = str(dri)
    environment["FAKE_KFD_GID"] = kfd_gid
    environment["FAKE_DRI_GID"] = dri_gid
    environment["FAKE_DRI_DEVICE_PATH"] = str(selected_dri_device)

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert (
        "Vector embedding runtime: rocm72 (mode: gpu, device: cuda)." in result.stdout
    )
    assert any(
        overlay in event and event.endswith(LAUNCH_UP_SUFFIX)
        for event in _events(events)
    )
    other_overlay = (
        "embedding-rocm-single-group.yaml"
        if overlay == "embedding-rocm.yaml"
        else "embedding-rocm.yaml"
    )
    assert not any(
        other_overlay in event and event.endswith(LAUNCH_UP_SUFFIX)
        for event in _events(events)
    )
    assert _rocm_records(root) == {
        (kfd_gid, dri_gid, str(kfd), str(dri)),
    }
    assert {kfd_gid, dri_gid}.isdisjoint({"0", "1"})


@pytest.mark.parametrize("requested", [None, "rocm72"])
def test_missing_rocm_top_level_nodes_fall_back_to_cpu(
    launcher,
    requested: str | None,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    nvidia_smi = root / "fake-bin" / "nvidia-smi"
    nvidia_smi.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    nvidia_smi.chmod(0o755)
    if requested is None:
        environment.pop("MATH_READER_PYTORCH_VARIANT")
    else:
        environment["MATH_READER_PYTORCH_VARIANT"] = requested
    environment["MATH_READER_ROCM_KFD_PATH"] = str(root / "missing-kfd")
    environment["MATH_READER_ROCM_DRI_PATH"] = str(root / "missing-dri")

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not worker_records.exists()
    assert not any("embedding-rocm" in event for event in _events(events))
    assert not _rocm_records(root)


def test_rocm_without_a_dri_device_fails_before_compose_up(launcher) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    kfd = root / "fake-dev" / "kfd"
    dri = root / "fake-dev" / "dri"
    dri.mkdir(parents=True)
    kfd.touch()
    environment["MATH_READER_PYTORCH_VARIANT"] = "rocm72"
    environment["MATH_READER_ROCM_KFD_PATH"] = str(kfd)
    environment["MATH_READER_ROCM_DRI_PATH"] = str(dri)

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "AMD ROCm device nodes could not be resolved." in result.stderr
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


@pytest.mark.parametrize("failed_device", ["kfd", "dri"])
def test_rocm_group_resolution_failure_is_direct(
    launcher,
    failed_device: str,
) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    kfd = root / "fake-dev" / "kfd"
    dri = root / "fake-dev" / "dri"
    dri.mkdir(parents=True)
    kfd.touch()
    selected_dri_device = dri / "card0"
    selected_dri_device.touch()
    environment.update(
        {
            "MATH_READER_PYTORCH_VARIANT": "rocm72",
            "MATH_READER_ROCM_KFD_PATH": str(kfd),
            "MATH_READER_ROCM_DRI_PATH": str(dri),
            "FAKE_KFD_GID": "44",
            "FAKE_DRI_GID": "109",
            "FAKE_DRI_DEVICE_PATH": str(selected_dri_device),
            "FAKE_STAT_FAIL_PATH": str(
                kfd if failed_device == "kfd" else selected_dri_device
            ),
        }
    )

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "AMD ROCm device groups could not be resolved." in result.stderr
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


def test_up_waits_for_legacy_host_worker_exit_before_compose(launcher) -> None:
    root, _config, events, worker_records, environment = launcher
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    legacy_pid = _start_orphaned_legacy_worker(pid_file, ignore_term=False)

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not pid_file.exists()
    with pytest.raises(ProcessLookupError):
        os.kill(legacy_pid, 0)
    assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))
    assert not worker_records.exists()


def test_up_aborts_and_preserves_live_legacy_worker_record(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    legacy_pid = _start_orphaned_legacy_worker(pid_file, ignore_term=True)
    environment["MATH_READER_LEGACY_WORKER_STOP_TIMEOUT_DECISECONDS"] = "1"

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "Legacy host worker is still running; startup aborted" in result.stderr
    assert "Started:" not in result.stdout
    assert pid_file.read_text(encoding="utf-8").strip() == str(legacy_pid)
    os.kill(legacy_pid, 0)
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


def test_up_rejects_ambiguous_legacy_process_without_signalling(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    sleeper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            "celery",
            "-A",
            "app.celery_app",
            "worker",
            "--queues=math_reader.ocr",
        ],
        cwd=root / "backend",
    )
    pid_file.write_text(f"{sleeper.pid}\n", encoding="ascii")
    try:
        result = _run(root, environment, "up")

        assert result.returncode != 0
        assert "ownership is ambiguous" in result.stderr
        assert sleeper.poll() is None
        assert pid_file.exists()
        assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux /proc")
@pytest.mark.parametrize("unreadable_attribute", ["cwd", "executable"])
def test_up_preserves_live_legacy_record_when_identity_target_is_deleted(
    launcher, unreadable_attribute: str
) -> None:
    root, _config, events, _worker_records, environment = launcher
    backend = root / "backend"
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    copied_executable = root / "deleted-python"
    executable = None
    if unreadable_attribute == "executable":
        shutil.copy2(sys.executable, copied_executable)
        executable = copied_executable
    sleeper = _start_legacy_shaped_process(backend, executable=executable)
    pid_file.write_text(f"{sleeper.pid}\n", encoding="ascii")
    if unreadable_attribute == "cwd":
        shutil.rmtree(backend)
        backend.mkdir()
    else:
        copied_executable.unlink()

    try:
        result = _run(root, environment, "up")

        assert result.returncode != 0
        assert "ownership is ambiguous" in result.stderr
        assert sleeper.poll() is None
        assert pid_file.read_text(encoding="ascii") == f"{sleeper.pid}\n"
        assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux /proc")
def test_up_removes_record_for_genuinely_exited_legacy_pid(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    exited = subprocess.Popen([sys.executable, "-c", "pass"])
    assert exited.wait(timeout=5) == 0
    pid_file.write_text(f"{exited.pid}\n", encoding="ascii")

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not pid_file.exists()
    assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux pidfd")
def test_up_removes_record_for_unreaped_exited_legacy_pid(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    system_python = shutil.which("python3", path=os.defpath)
    if (
        system_python is None
        or subprocess.run(
            [
                system_python,
                "-c",
                "import os; raise SystemExit(0 if hasattr(os, 'pidfd_open') else 1)",
            ],
            check=False,
        ).returncode
    ):
        pytest.skip("system Python does not expose pidfd_open")
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    zombie_parent = subprocess.Popen(
        [
            system_python,
            "-c",
            (
                "import os,time; pid=os.fork(); "
                "(os._exit(0) if pid == 0 else None); "
                "print(pid, flush=True); time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert zombie_parent.stdout is not None
        exited_pid = int(zombie_parent.stdout.readline())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            stat_line = (Path("/proc") / str(exited_pid) / "stat").read_text(
                encoding="ascii"
            )
            if stat_line[stat_line.rfind(")") + 2 :].split()[0] == "Z":
                break
            time.sleep(0.01)
        else:
            pytest.fail("child process did not become a zombie")
        pid_file.write_text(f"{exited_pid}\n", encoding="ascii")
        (root / "fake-bin" / "python3").symlink_to(system_python)

        result = _run(root, environment, "up")

        assert result.returncode == 0, result.stderr
        assert not pid_file.exists()
        assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))
    finally:
        zombie_parent.terminate()
        zombie_parent.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses Linux /proc")
@pytest.mark.parametrize("mutation", ["command", "start_token", "malformed"])
def test_down_never_signals_mismatched_host_agent_record(
    launcher, mutation: str
) -> None:
    root, _config, _events_path, _worker_records, environment = launcher
    agent_path = root / "scripts" / "host_tool_agent.py"
    agent_path.write_text("# identity marker\n", encoding="utf-8")
    record_path = root / ".runtime" / "host-tool-agent.pid"
    record_path.parent.mkdir(parents=True)
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], cwd=root
    )
    try:
        if mutation == "malformed":
            record_path.write_text("not-json\n", encoding="ascii")
        else:
            record = _agent_ownership_record(root, sleeper)
            if mutation == "start_token":
                record["start_token"] = str(int(record["start_token"]) + 1)
            record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

        result = _run(root, environment, "down")

        assert result.returncode != 0
        assert "no signal was sent" in result.stderr
        assert sleeper.poll() is None
        assert record_path.exists()
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)


@pytest.mark.parametrize("command", ["down", "ps"])
def test_non_starting_commands_do_not_create_bind_mount_directories(
    launcher,
    command: str,
) -> None:
    root, _config, _events, _worker_records, environment = launcher
    config = root / "home" / "uncreated-config" / "config.json"
    cache = root / "home" / "uncreated-cache" / "huggingface"
    environment.update(
        {
            "FAKE_CONFIG_FILE": str(config),
            "FAKE_HF_CACHE_DIR": str(cache),
            "MATH_READER_CONFIG_PATH": str(config),
            "MATH_READER_HF_CACHE_DIR": str(cache),
        }
    )

    result = _run(root, environment, command)

    assert result.returncode == 0, result.stderr
    assert not config.parent.exists()
    assert not cache.exists()


def test_up_rejects_runtime_symlink_before_creating_host_tool_spool(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    outside = root / "outside-runtime"
    outside.mkdir()
    (root / ".runtime").symlink_to(outside, target_is_directory=True)

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "Runtime path must be a private directory" in result.stderr
    assert not (outside / "host-tool-jobs").exists()
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))


def test_mineru_up_aborts_when_obsolete_glm_service_cannot_stop(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    environment["FAKE_COMPOSE_STOP_STATUS"] = "17"

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "compose stop failed" in result.stderr
    assert "Started:" not in result.stdout
    assert not worker_records.exists()
    recorded = _events(events)
    assert sum(event.endswith(" stop ocr") for event in recorded) == 1
    stop_index = next(
        index for index, event in enumerate(recorded) if event.endswith(" stop ocr")
    )
    assert not any(" build " in event for event in recorded[stop_index + 1 :])
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in recorded)


def test_glmocr_to_mineru_up_stops_incompatible_ocr_service_before_compose(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    glm_started = _run(root, environment, "up")
    assert glm_started.returncode == 0, glm_started.stderr

    _write_preference(config, {"provider": "mineru", "mineru_path": None})
    mineru_started = _run(root, environment, "up")

    assert mineru_started.returncode == 0, mineru_started.stderr
    recorded = _events(events)
    stop_index = next(
        index for index, event in enumerate(recorded) if event.endswith(" stop ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded[stop_index + 1 :], stop_index + 1)
        if event.endswith(LAUNCH_UP_SUFFIX)
    )
    assert stop_index < up_index
    assert not worker_records.exists()


def test_restart_stops_the_complete_stack_before_selecting_saved_mineru_mode(
    launcher,
) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_path": None})

    result = _run(root, environment, "restart")

    assert result.returncode == 0, result.stderr
    recorded = _events(events)
    down_index = next(
        index
        for index, event in enumerate(recorded)
        if event.startswith("docker profiles=glmocr ") and event.endswith(" down")
    )
    stop_index = next(
        index for index, event in enumerate(recorded) if event.endswith(" stop ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(LAUNCH_UP_SUFFIX)
    )
    assert down_index < stop_index < up_index


def test_down_manages_compose_without_touching_legacy_worker_record(launcher) -> None:
    root, _config, events, _worker_records, environment = launcher
    pid_file = root / ".runtime" / "prod-worker.pid"
    pid_file.parent.mkdir(parents=True)
    legacy_pid = _start_orphaned_legacy_worker(pid_file, ignore_term=True)

    stopped = _run(root, environment, "down")

    assert stopped.returncode == 0, stopped.stderr
    assert pid_file.read_text(encoding="utf-8").strip() == str(legacy_pid)
    os.kill(legacy_pid, 0)
    assert any(event.endswith(" down") for event in _events(events))


def test_saved_config_is_parsed_by_application_adapter(launcher) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert any(
        event.startswith("docker profiles=glmocr compose --env-file /dev/null ")
        and event.endswith(" build backend external-source-worker")
        for event in _events(events)
    )
    assert "OCR mode: glmocr" in result.stdout


def test_up_builds_backend_images_once_and_builds_no_backend_consumers(
    launcher,
) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    recorded = _events(events)
    assert (
        sum(
            event.endswith(" build backend external-source-worker")
            for event in recorded
        )
        == 1
    )
    assert (
        sum(event.endswith(" build postgres frontend ocr") for event in recorded) == 1
    )
    assert not any(
        event.endswith((" build migrate", " build worker")) for event in recorded
    )
    assert any(event.endswith(LAUNCH_UP_SUFFIX) for event in recorded)


def test_invalid_saved_config_stops_before_compose_up(launcher) -> None:
    root, config, events, _worker_records, environment = launcher
    config.write_text("{not-json", encoding="utf-8")

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "saved application settings are invalid" in result.stderr
    assert not any(event.endswith(LAUNCH_UP_SUFFIX) for event in _events(events))
