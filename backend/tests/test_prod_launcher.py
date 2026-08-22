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
    (root / "compose.prod.yaml").write_text("services: {}\n", encoding="utf-8")
    (backend / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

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
fi

if [[ "$1" == "compose" ]]; then
  [[ "$MATH_READER_CONFIG_DIR/$MATH_READER_CONFIG_BASENAME" == "$FAKE_CONFIG_FILE" ]]
  [[ "$MATH_READER_HF_CACHE_DIR" == "$FAKE_HF_CACHE_DIR" ]]
  [[ "$MATH_READER_HOST_UID" == "$(id -u)" ]]
  [[ "$MATH_READER_HOST_GID" == "$(id -g)" ]]
  [[ "$MATH_READER_HOST_USERNAME" == "$(id -un)" ]]
  if [[ "$*" == *" stop worker ocr" && "${FAKE_COMPOSE_STOP_STATUS:-0}" -ne 0 ]]; then
    printf 'compose stop failed\n' >&2
    exit "$FAKE_COMPOSE_STOP_STATUS"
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

    pid_file = root / ".runtime" / "prod-worker.pid"
    if pid_file.exists():
        pid = int(pid_file.read_text(encoding="utf-8"))
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run(
    root: Path,
    environment: dict[str, str],
    command: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(root / "scripts" / "prod.sh"), command],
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


def test_fresh_up_needs_no_env_file_and_defaults_to_glmocr(launcher) -> None:
    root, _config, events, worker_records, environment = launcher

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not (root / ".env").exists()
    assert (root / "home" / ".cache" / "huggingface").is_dir()
    assert not worker_records.exists()
    assert "OCR mode: glmocr" in result.stdout
    assert "Vector embedding runtime: cpu (mode: gpu, device: cpu)." in result.stdout
    assert any(
        event.startswith("docker profiles=glmocr compose --env-file /dev/null ")
        and event.endswith(" up --no-build -d")
        for event in _events(events)
    )


def test_mineru_up_starts_plain_host_worker_with_saved_preference(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    executable = "/opt/mineru/bin/mineru"
    _write_preference(
        config,
        {"provider": "mineru", "mineru_executable": executable},
    )
    environment["COMPOSE_PROFILES"] = "glmocr"

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    _wait_for_path(worker_records)
    [record] = [
        json.loads(line)
        for line in worker_records.read_text(encoding="utf-8").splitlines()
    ]
    assert record["cwd"] == str(root / "backend")
    assert record["argv"] == [
        "run",
        "--extra",
        "cpu",
        "celery",
        "-A",
        "app.celery_app",
        "worker",
        "--loglevel=info",
        "--queues=math_reader.ocr",
        "--concurrency=1",
    ]
    assert json.loads(record["preference"]) == {
        "provider": "mineru",
        "mineru_executable": executable,
    }
    assert record["environment"] == {
        "DATABASE_URL": (
            "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
        ),
        "SYNC_DATABASE_URL": (
            "postgresql+psycopg://postgres:postgres@localhost:5433/math_reader"
        ),
        "REDIS_URL": "redis://localhost:6380/0",
        "CELERY_BROKER_URL": "redis://localhost:6380/0",
        "OCR_ENABLED": "true",
        "OCR_MANAGE_CONTAINER": "false",
        "EMBEDDING_DEVICE": "cpu",
        "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE": '{"device":"gpu"}',
    }
    recorded = _events(events)
    stop_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" stop worker ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" up --no-build -d")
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
        and event.endswith(" up --no-build -d")
        for event in recorded
    )
    pid_file = root / ".runtime" / "prod-worker.pid"
    assert pid_file.read_text(encoding="utf-8").strip().isdigit()


def test_detected_cuda_profile_reaches_container_and_host_worker(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    nvidia_smi = root / "fake-bin" / "nvidia-smi"
    nvidia_smi.write_text(
        "#!/usr/bin/env bash\nprintf 'GPU 0: test\\n'\n", encoding="utf-8"
    )
    nvidia_smi.chmod(0o755)
    environment.pop("MATH_READER_PYTORCH_VARIANT")

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    _wait_for_path(worker_records)
    [record] = [
        json.loads(line)
        for line in worker_records.read_text(encoding="utf-8").splitlines()
    ]
    assert record["environment"]["EMBEDDING_DEVICE"] == "cuda"
    assert record["argv"][:4] == ["run", "--extra", "cu128", "celery"]
    assert "Vector embedding runtime: cu128 (mode: gpu, device: cuda)." in result.stdout
    assert any(
        "compose.embedding-gpu.yaml" in event and event.endswith(" up --no-build -d")
        for event in _events(events)
    )


def test_cpu_preference_keeps_detected_cuda_build_off_the_gpu(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(
        config,
        {"provider": "mineru", "mineru_executable": None},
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
    _wait_for_path(worker_records)
    [record] = [
        json.loads(line)
        for line in worker_records.read_text(encoding="utf-8").splitlines()
    ]
    assert record["environment"]["EMBEDDING_DEVICE"] == "cpu"
    assert (
        record["environment"]["MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE"]
        == '{"device":"cpu"}'
    )
    assert record["argv"][:4] == ["run", "--extra", "cu128", "celery"]
    assert "Vector embedding runtime: cu128 (mode: cpu, device: cpu)." in result.stdout
    assert not any(
        "compose.embedding-gpu.yaml" in event and event.endswith(" up --no-build -d")
        for event in _events(events)
    )


@pytest.mark.parametrize(
    ("requested", "kfd_gid", "dri_gid", "dri_node", "overlay"),
    [
        (None, "44", "109", "card0", "compose.embedding-rocm.yaml"),
        ("rocm72", "44", "109", "renderD128", "compose.embedding-rocm.yaml"),
        (
            None,
            "109",
            "109",
            "renderD128",
            "compose.embedding-rocm-single-group.yaml",
        ),
        (
            "rocm72",
            "109",
            "109",
            "card0",
            "compose.embedding-rocm-single-group.yaml",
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
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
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
    _wait_for_path(worker_records)
    [record] = [
        json.loads(line)
        for line in worker_records.read_text(encoding="utf-8").splitlines()
    ]
    assert record["environment"]["EMBEDDING_DEVICE"] == "cuda"
    assert record["argv"][:4] == ["run", "--extra", "rocm72", "celery"]
    assert (
        "Vector embedding runtime: rocm72 (mode: gpu, device: cuda)." in result.stdout
    )
    assert any(
        overlay in event and event.endswith(" up --no-build -d")
        for event in _events(events)
    )
    other_overlay = (
        "compose.embedding-rocm-single-group.yaml"
        if overlay == "compose.embedding-rocm.yaml"
        else "compose.embedding-rocm.yaml"
    )
    assert not any(
        other_overlay in event and event.endswith(" up --no-build -d")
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
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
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
    _wait_for_path(worker_records)
    [record] = [
        json.loads(line)
        for line in worker_records.read_text(encoding="utf-8").splitlines()
    ]
    assert record["environment"]["EMBEDDING_DEVICE"] == "cpu"
    assert record["argv"][:4] == ["run", "--extra", "cpu", "celery"]
    assert not any("compose.embedding-rocm" in event for event in _events(events))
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
    assert not any(event.endswith(" up --no-build -d") for event in _events(events))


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
    assert not any(event.endswith(" up --no-build -d") for event in _events(events))


def test_mineru_uv_preflight_does_not_stop_running_worker(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    started = _run(root, environment, "up")
    assert started.returncode == 0, started.stderr
    _wait_for_path(worker_records)
    pid_file = root / ".runtime" / "prod-worker.pid"
    worker_pid = int(pid_file.read_text(encoding="utf-8"))
    event_count = len(_events(events))

    (root / "fake-bin" / "uv").unlink()
    path_without_uv = [
        directory
        for directory in environment["PATH"].split(os.pathsep)
        if shutil.which("uv", path=directory) is None
    ]
    environment["PATH"] = os.pathsep.join(path_without_uv)

    failed = _run(root, environment, "up")

    assert failed.returncode != 0
    assert "requires uv" in failed.stderr
    assert pid_file.read_text(encoding="utf-8").strip() == str(worker_pid)
    os.kill(worker_pid, 0)
    later_events = _events(events)[event_count:]
    assert "worker-term" not in later_events
    assert not any(event.endswith(" stop worker ocr") for event in later_events)


def test_immediate_host_worker_failure_is_reported(launcher) -> None:
    root, config, _events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    environment["FAKE_WORKER_EXIT_STATUS"] = "19"

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "Host Celery worker exited during startup" in result.stderr
    assert "simulated worker startup failure" in result.stderr
    assert "Started:" not in result.stdout
    assert not (root / ".runtime" / "prod-worker.pid").exists()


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


def test_mineru_up_aborts_when_incompatible_compose_workers_cannot_stop(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    environment["FAKE_COMPOSE_STOP_STATUS"] = "17"

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "compose stop failed" in result.stderr
    assert "Ready:" not in result.stdout
    assert not worker_records.exists()
    recorded = _events(events)
    assert sum(event.endswith(" stop worker ocr") for event in recorded) == 1
    stop_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" stop worker ocr")
    )
    assert not any(" build " in event for event in recorded[stop_index + 1 :])
    assert not any(event.endswith(" up --no-build -d") for event in recorded)


def test_glmocr_to_mineru_up_stops_incompatible_services_before_host_worker(
    launcher,
) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    glm_started = _run(root, environment, "up")
    assert glm_started.returncode == 0, glm_started.stderr

    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    mineru_started = _run(root, environment, "up")

    assert mineru_started.returncode == 0, mineru_started.stderr
    _wait_for_path(worker_records)
    recorded = _events(events)
    stop_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" stop worker ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded[stop_index + 1 :], stop_index + 1)
        if event.endswith(" up --no-build -d")
    )
    worker_index = recorded.index("worker-start")
    assert stop_index < up_index < worker_index


def test_restart_stops_the_complete_stack_before_selecting_saved_mineru_mode(
    launcher,
) -> None:
    root, config, events, _worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})

    result = _run(root, environment, "restart")

    assert result.returncode == 0, result.stderr
    recorded = _events(events)
    down_index = next(
        index
        for index, event in enumerate(recorded)
        if event.startswith("docker profiles=glmocr ") and event.endswith(" down")
    )
    stop_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" stop worker ocr")
    )
    up_index = next(
        index
        for index, event in enumerate(recorded)
        if event.endswith(" up --no-build -d")
    )
    assert down_index < stop_index < up_index


def test_down_sends_normal_term_and_removes_worker_pid(launcher) -> None:
    root, config, events, worker_records, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    started = _run(root, environment, "up")
    assert started.returncode == 0, started.stderr
    _wait_for_path(worker_records)

    stopped = _run(root, environment, "down")

    assert stopped.returncode == 0, stopped.stderr
    assert not (root / ".runtime" / "prod-worker.pid").exists()
    for _ in range(100):
        if "worker-term" in _events(events):
            break
        time.sleep(0.01)
    assert "worker-term" in _events(events)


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
    assert any(event.endswith(" up --no-build -d") for event in recorded)


def test_invalid_saved_config_stops_before_compose_up(launcher) -> None:
    root, config, events, _worker_records, environment = launcher
    config.write_text("{not-json", encoding="utf-8")

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "saved application settings are invalid" in result.stderr
    assert not any(event.endswith(" up --no-build -d") for event in _events(events))


def test_launcher_contains_no_process_supervisor_protocol() -> None:
    script = (REPOSITORY_ROOT / "scripts" / "prod.sh").read_text(encoding="utf-8")

    for obsolete in (
        "setsid",
        "process_start_time",
        "process_group_is_alive",
        "WORKER_TOKEN",
        "prod-worker.owner",
        "kill -KILL",
    ):
        assert obsolete not in script
