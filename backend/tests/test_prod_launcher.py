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
    (root / ".env").write_text(
        "\n".join(
            (
                "DB_NAME=math_reader",
                "DB_USER=postgres",
                "DB_PASSWORD=postgres",
                "BACKEND_PORT=8000",
                "FRONTEND_PORT=3000",
                "NEXT_PUBLIC_API_URL=http://localhost:8000",
                "LLM_API_KEY=test-key",
                "LLM_MODEL=test-model",
                "LLM_PROVIDER=openai",
                "LLM_BASE_URL=",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    config = root / "config.json"
    events = root / "events.log"
    worker_records = root / "worker-records.jsonl"
    descendant_pid = root / "descendant.pid"
    docker = fake_bin / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf 'docker profiles=%s %s\n' "${COMPOSE_PROFILES-}" "$*" >>"$FAKE_EVENTS_LOG"
if [[ "$1" == "volume" ]]; then
  exit 0
fi
if [[ "$1" == "build" ]]; then
  actual=("$@")
  expected=(
    build
    --file "$FAKE_CHECKOUT_ROOT/backend/Dockerfile"
    --tag math-reader-backend:local
    "$FAKE_CHECKOUT_ROOT/backend"
  )
  [[ "$#" -eq "${#expected[@]}" ]] || exit 41
  for index in "${!expected[@]}"; do
    [[ "${actual[$index]}" == "${expected[$index]}" ]] || exit 41
  done
  : >"$FAKE_CURRENT_PARSER_IMAGE"
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  # Model the stale-but-present local tag that must not suppress a fresh build.
  exit 0
fi
if [[ "$1" == "run" ]]; then
  for argument in "$@"; do
    if [[ "$argument" == "alpine:3" ]]; then
      if [[ "${FAKE_CONFIG_READ_ERROR-0}" == "1" ]]; then
        exit 13
      fi
      if [[ -f "$FAKE_CONFIG_FILE" ]]; then
        cat "$FAKE_CONFIG_FILE"
        exit 0
      fi
      exit 3
    fi
    if [[ "$argument" == "app.settings.ocr_launcher" ]]; then
      [[ -f "$FAKE_CURRENT_PARSER_IMAGE" ]] || exit 42
      printf 'parser\n' >>"$FAKE_EVENTS_LOG"
      PYTHONPATH="$REAL_BACKEND_ROOT" exec "$REAL_PYTHON" -m app.settings.ocr_launcher
    fi
  done
fi
if [[ "$1" == "compose" ]]; then
  if [[ "${FAKE_FORBID_LIVE_OWNER-0}" == "1" && "$*" == *" up -d"* ]]; then
    owner="$FAKE_CHECKOUT_ROOT/.runtime/prod-worker.owner"
    if [[ -f "$owner" ]]; then
      pid="$(sed -n 's/^pid=//p' "$owner")"
      if kill -0 -- "-$pid" 2>/dev/null; then
        printf 'Compose worker started before host group settled.\n' >&2
        exit 42
      fi
    fi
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
"$REAL_PYTHON" -c '
import json, os, sys
record = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "preference": os.environ["MATH_READER_OCR_BOOT_PREFERENCE"],
    "worker_environment": {
        name: os.environ[name]
        for name in (
            "DATABASE_URL", "SYNC_DATABASE_URL", "REDIS_URL",
            "CELERY_BROKER_URL", "OCR_ENABLED", "OCR_MANAGE_CONTAINER",
            "OCR_API_HOST", "OCR_API_PORT",
            "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS",
            "STATEMENT_TASK_TIME_LIMIT_SECONDS", "APP_EXTRACTION_CONCURRENCY",
            "APP_EXTRACTION_DELAY_SECONDS", "APP_EXTRACTION_DELAY_AFTER_REQUEST",
        )
    },
    "pid": os.getppid(),
}
with open(os.environ["FAKE_WORKER_RECORDS"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(record) + "\\n")
with open(os.environ["FAKE_EVENTS_LOG"], "a", encoding="utf-8") as stream:
    stream.write("worker-start\\n")
' "$@"
if [[ "${FAKE_TERM_RESISTANT_CHILD-0}" == "1" ]]; then
  "$REAL_PYTHON" -c '
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    stream.write(str(os.getpid()))
while True:
    time.sleep(1)
' "$FAKE_DESCENDANT_PID_FILE" &
  child=$!
  trap 'exit 0' TERM INT
  while kill -0 "$child" 2>/dev/null; do
    wait "$child" || true
  done
else
  trap 'exit 0' TERM INT
  while true; do
    sleep 1 &
    wait $! || true
  done
fi
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    environment = {
        **os.environ,
        "FAKE_CONFIG_FILE": str(config),
        "FAKE_CHECKOUT_ROOT": str(root),
        "FAKE_CURRENT_PARSER_IMAGE": str(root / "current-parser-image"),
        "FAKE_DESCENDANT_PID_FILE": str(descendant_pid),
        "FAKE_EVENTS_LOG": str(events),
        "FAKE_WORKER_RECORDS": str(worker_records),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "REAL_BACKEND_ROOT": str(BACKEND_ROOT),
        "REAL_PYTHON": sys.executable,
    }
    yield root, config, events, worker_records, descendant_pid, environment

    pids: set[int] = set()
    owner = root / ".runtime" / "prod-worker.owner"
    if owner.exists():
        fields = dict(
            line.split("=", 1)
            for line in owner.read_text(encoding="utf-8").splitlines()
        )
        pids.add(int(fields["pid"]))
    if worker_records.exists():
        pids.update(
            json.loads(line)["pid"]
            for line in worker_records.read_text(encoding="utf-8").splitlines()
        )
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run(
    root: Path,
    environment: dict[str, str],
    command: str,
    *,
    timeout: float = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(root / "scripts" / "prod.sh"), command],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _owner_fields(root: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in (root / ".runtime" / "prod-worker.owner")
        .read_text(encoding="utf-8")
        .splitlines()
    )


def _owner_pid(root: Path) -> int:
    return int(_owner_fields(root)["pid"])


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _group_is_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _events(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _worker_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_preference(config: Path, preference: dict[str, object]) -> None:
    config.write_text(
        json.dumps({"schema_version": 1, "ocr": preference}),
        encoding="utf-8",
    )


def _process_start_time(pid: int) -> str:
    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    return stat.rsplit(") ", 1)[1].split()[19]


def test_host_worker_uses_backend_cwd_and_exact_launch_contract(launcher) -> None:
    root, config, _events_path, records_path, _descendant, environment = launcher
    executable = '/opt/My MinerU/"quoted"\\bin/line\\n/mineru'
    _write_preference(
        config,
        {"provider": "mineru", "mineru_executable": executable},
    )

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    [record] = _worker_records(records_path)
    assert record["cwd"] == str(root / "backend")
    assert record["argv"] == [
        "run",
        "--project",
        str(root / "backend"),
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
    assert record["worker_environment"] == {
        "DATABASE_URL": "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader",
        "SYNC_DATABASE_URL": "postgresql+psycopg://postgres:postgres@localhost:5433/math_reader",
        "REDIS_URL": "redis://localhost:6380/0",
        "CELERY_BROKER_URL": "redis://localhost:6380/0",
        "OCR_ENABLED": "true",
        "OCR_MANAGE_CONTAINER": "false",
        "OCR_API_HOST": "127.0.0.1",
        "OCR_API_PORT": "8080",
        "STATEMENT_TASK_SOFT_TIME_LIMIT_SECONDS": "18000",
        "STATEMENT_TASK_TIME_LIMIT_SECONDS": "18300",
        "APP_EXTRACTION_CONCURRENCY": "2",
        "APP_EXTRACTION_DELAY_SECONDS": "15",
        "APP_EXTRACTION_DELAY_AFTER_REQUEST": "5",
    }


def test_backend_cwd_can_import_real_celery_application() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "from app.celery_app import celery_app"],
        cwd=BACKEND_ROOT,
        env={
            **os.environ,
            "MATH_READER_OCR_BOOT_PREFERENCE": '{"provider":"glmocr"}',
        },
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr


def test_saved_config_rebuilds_current_parser_image_before_parsing(launcher) -> None:
    root, config, events_path, _records, _descendant, environment = launcher
    _write_preference(config, {"provider": "glmocr"})

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    events = _events(events_path)
    expected_build = (
        "docker profiles= build "
        f"--file {root / 'backend' / 'Dockerfile'} "
        "--tag math-reader-backend:local "
        f"{root / 'backend'}"
    )
    build_index = next(
        index for index, event in enumerate(events) if event == expected_build
    )
    parser_index = events.index("parser")
    assert build_index < parser_index


def test_fresh_glm_up_defaults_without_starting_a_host_worker(launcher) -> None:
    root, _config, events_path, records_path, _descendant, environment = launcher

    result = _run(root, environment, "up")

    assert result.returncode == 0, result.stderr
    assert not records_path.exists()
    assert not (root / ".runtime" / "prod-worker.owner").exists()
    assert any(
        event.startswith("docker profiles=glmocr compose ") and event.endswith(" up -d")
        for event in _events(events_path)
    )


def test_repeated_mineru_up_replaces_and_settles_the_owned_group(launcher) -> None:
    root, config, _events_path, _records, _descendant, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})

    first = _run(root, environment, "up")
    assert first.returncode == 0, first.stderr
    first_pid = _owner_pid(root)
    second = _run(root, environment, "up")
    assert second.returncode == 0, second.stderr
    second_pid = _owner_pid(root)

    assert second_pid != first_pid
    assert not _group_is_alive(first_pid)
    assert _is_alive(second_pid)


@pytest.mark.parametrize("switch_command", ["up", "restart"])
def test_mineru_to_glm_settles_host_before_compose_worker_start(
    launcher, switch_command: str
) -> None:
    root, config, _events_path, _records, _descendant, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    first = _run(root, environment, "up")
    assert first.returncode == 0, first.stderr
    first_pid = _owner_pid(root)
    _write_preference(config, {"provider": "glmocr"})

    switched = _run(
        root,
        {**environment, "FAKE_FORBID_LIVE_OWNER": "1"},
        switch_command,
    )

    assert switched.returncode == 0, switched.stderr
    assert not _group_is_alive(first_pid)
    assert not (root / ".runtime" / "prod-worker.owner").exists()


def test_glm_to_mineru_up_stops_profiled_services_before_host_worker(launcher) -> None:
    root, config, events_path, _records, _descendant, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    first = _run(root, environment, "up")
    assert first.returncode == 0, first.stderr
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    before_switch = len(_events(events_path))

    switched = _run(root, environment, "up")

    assert switched.returncode == 0, switched.stderr
    transition_events = _events(events_path)[before_switch:]
    expected_stop = (
        f" compose --env-file {root / '.env'} -f {root / 'compose.prod.yaml'} "
        "stop worker ocr"
    )
    stop_index = next(
        index
        for index, event in enumerate(transition_events)
        if event.endswith(expected_stop)
    )
    worker_index = transition_events.index("worker-start")
    assert stop_index < worker_index


@pytest.mark.parametrize("saved_provider", ["glmocr", "mineru"])
def test_down_settles_host_owner_regardless_of_saved_preference(
    launcher, saved_provider: str
) -> None:
    root, config, events_path, _records, _descendant, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    started = _run(root, environment, "up")
    assert started.returncode == 0, started.stderr
    worker_pid = _owner_pid(root)
    preference: dict[str, object] = {"provider": saved_provider}
    if saved_provider == "mineru":
        preference["mineru_executable"] = None
    _write_preference(config, preference)

    stopped = _run(root, environment, "down")

    assert stopped.returncode == 0, stopped.stderr
    assert not _group_is_alive(worker_pid)
    assert not (root / ".runtime" / "prod-worker.owner").exists()
    assert (
        "docker profiles=glmocr compose "
        f"--env-file {root / '.env'} -f {root / 'compose.prod.yaml'} down"
    ) in _events(events_path)


def test_term_exited_leader_retains_group_capability_through_kill(launcher) -> None:
    root, config, _events_path, _records, descendant, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    resistant_environment = {**environment, "FAKE_TERM_RESISTANT_CHILD": "1"}
    started = _run(root, resistant_environment, "up")
    assert started.returncode == 0, started.stderr
    worker_pgid = _owner_pid(root)
    for _ in range(100):
        if descendant.exists():
            break
        time.sleep(0.01)
    child_pid = int(descendant.read_text(encoding="utf-8"))

    stopped = _run(root, resistant_environment, "down", timeout=40)

    assert stopped.returncode == 0, stopped.stderr
    assert "Force-stopping host worker process group" in stopped.stdout
    assert not _group_is_alive(worker_pgid)
    assert not _is_alive(child_pid)
    assert not (root / ".runtime" / "prod-worker.owner").exists()


@pytest.mark.parametrize("mismatch", ["token", "start_time"])
def test_stale_owner_mismatches_never_signal_unrelated_group(
    launcher, mismatch: str
) -> None:
    root, _config, _events_path, _records, _descendant, environment = launcher
    token = "unrelated-token"
    unrelated = subprocess.Popen(
        ["sleep", "30"],
        env={**os.environ, "MATH_READER_PROD_WORKER_TOKEN": token},
        start_new_session=True,
    )
    try:
        start_time = _process_start_time(unrelated.pid)
        if mismatch == "token":
            token = "wrong-token"
        else:
            start_time = str(int(start_time) + 1)
        runtime = root / ".runtime"
        runtime.mkdir()
        (runtime / "prod-worker.owner").write_text(
            f"pid={unrelated.pid}\nstart_time={start_time}\ntoken={token}\n",
            encoding="utf-8",
        )

        down = _run(root, environment, "down")

        assert down.returncode == 0, down.stderr
        assert unrelated.poll() is None
        assert not (runtime / "prod-worker.owner").exists()
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


@pytest.mark.parametrize(
    "payload",
    [
        "MISSING",
        "{malformed-json",
        '{"schema_version":2,"ocr":{"provider":"glmocr"}}',
        '{"schema_version":1,"ocr":{"provider":"mineru"}}',
    ],
)
def test_invalid_present_configuration_starts_nothing(launcher, payload: str) -> None:
    root, config, events_path, records_path, _descendant, environment = launcher
    config.write_text(payload, encoding="utf-8")

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "OCR configuration is invalid" in result.stderr
    assert not any(" compose " in event for event in _events(events_path))
    assert not records_path.exists()
    assert not (root / ".runtime" / "prod-worker.owner").exists()


def test_unreadable_configuration_starts_nothing(launcher) -> None:
    root, config, events_path, records_path, _descendant, environment = launcher
    _write_preference(config, {"provider": "glmocr"})
    unreadable_environment = {**environment, "FAKE_CONFIG_READ_ERROR": "1"}

    result = _run(root, unreadable_environment, "up")

    assert result.returncode != 0
    assert "Could not read OCR preference" in result.stderr
    assert not any(" compose " in event for event in _events(events_path))
    assert not records_path.exists()


def test_invalid_configuration_still_settles_existing_host_owner(launcher) -> None:
    root, config, events_path, records_path, _descendant, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})
    started = _run(root, environment, "up")
    assert started.returncode == 0, started.stderr
    worker_pgid = _owner_pid(root)
    previous_event_count = len(_events(events_path))
    previous_worker_count = len(_worker_records(records_path))
    config.write_text("{malformed-json", encoding="utf-8")

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert not _group_is_alive(worker_pgid)
    assert not (root / ".runtime" / "prod-worker.owner").exists()
    assert not any(
        " compose " in event for event in _events(events_path)[previous_event_count:]
    )
    assert len(_worker_records(records_path)) == previous_worker_count
