from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest


BACKEND_ROOT = Path(__file__).parents[1]
REPOSITORY_ROOT = BACKEND_ROOT.parent


@pytest.fixture
def launcher(tmp_path: Path):
    root = tmp_path / "checkout"
    scripts = root / "scripts"
    fake_bin = root / "fake-bin"
    scripts.mkdir(parents=True)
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
    compose_log = root / "compose.log"
    worker_log = root / "worker-env.jsonl"
    worker_args = root / "worker-args.log"
    docker = fake_bin / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == "volume" ]]; then
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  exit 0
fi
if [[ "$1" == "run" ]]; then
  for argument in "$@"; do
    if [[ "$argument" == "alpine:3" ]]; then
      if [[ -f "$FAKE_CONFIG_FILE" ]]; then
        cat "$FAKE_CONFIG_FILE"
      else
        printf 'MISSING\n'
      fi
      exit 0
    fi
    if [[ "$argument" == "app.settings.ocr_launcher" ]]; then
      PYTHONPATH="$REAL_BACKEND_ROOT" exec "$REAL_PYTHON" -m app.settings.ocr_launcher
    fi
  done
fi
if [[ "$1" == "compose" ]]; then
  printf '%s\n' "$*" >>"$FAKE_COMPOSE_LOG"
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
printf '%s\n' "$MATH_READER_OCR_BOOT_PREFERENCE" >>"$FAKE_WORKER_ENV_LOG"
printf '%s\n' "$*" >>"$FAKE_WORKER_ARGS_LOG"
trap 'exit 0' TERM INT
while true; do
  sleep 1 &
  wait $! || true
done
""",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    environment = {
        **os.environ,
        "FAKE_COMPOSE_LOG": str(compose_log),
        "FAKE_CONFIG_FILE": str(config),
        "FAKE_WORKER_ARGS_LOG": str(worker_args),
        "FAKE_WORKER_ENV_LOG": str(worker_log),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "REAL_BACKEND_ROOT": str(BACKEND_ROOT),
        "REAL_PYTHON": sys.executable,
    }
    yield root, config, compose_log, worker_log, worker_args, environment

    owner = root / ".runtime" / "prod-worker.owner"
    if owner.exists():
        pid = int(
            dict(line.split("=", 1) for line in owner.read_text().splitlines())["pid"]
        )
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run(
    root: Path, environment: dict[str, str], command: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(root / "scripts" / "prod.sh"), command],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _owner_pid(root: Path) -> int:
    fields = dict(
        line.split("=", 1)
        for line in (root / ".runtime" / "prod-worker.owner")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return int(fields["pid"])


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _write_preference(config: Path, preference: dict[str, object]) -> None:
    config.write_text(
        json.dumps({"schema_version": 1, "ocr": preference}),
        encoding="utf-8",
    )


def test_mode_switch_restart_stops_owned_worker_and_preserves_preference(
    launcher,
) -> None:
    root, config, compose_log, worker_log, worker_args, environment = launcher
    executable = '/opt/My MinerU/"quoted"\\bin/mineru'
    _write_preference(
        config,
        {"provider": "mineru", "mineru_executable": executable},
    )

    first = _run(root, environment, "up")
    assert first.returncode == 0, first.stderr
    first_pid = _owner_pid(root)
    assert _is_alive(first_pid)
    serialized = json.loads(worker_log.read_text(encoding="utf-8").splitlines()[0])
    assert serialized == {
        "provider": "mineru",
        "mineru_executable": executable,
    }
    assert "celery -A app.celery_app worker" in worker_args.read_text()
    assert "--queues=math_reader.ocr --concurrency=1" in worker_args.read_text()

    _write_preference(config, {"provider": "glmocr"})
    restarted = _run(root, environment, "restart")

    assert restarted.returncode == 0, restarted.stderr
    assert not _is_alive(first_pid)
    assert not (root / ".runtime" / "prod-worker.owner").exists()
    assert len(worker_log.read_text(encoding="utf-8").splitlines()) == 1
    compose_calls = compose_log.read_text(encoding="utf-8").splitlines()
    assert any(call.endswith("down") for call in compose_calls)
    assert any(call.endswith("up -d") for call in compose_calls)


def test_repeated_mineru_up_replaces_the_owned_worker(launcher) -> None:
    root, config, _compose_log, _worker_log, _worker_args, environment = launcher
    _write_preference(config, {"provider": "mineru", "mineru_executable": None})

    first = _run(root, environment, "up")
    assert first.returncode == 0, first.stderr
    first_pid = _owner_pid(root)
    second = _run(root, environment, "up")
    assert second.returncode == 0, second.stderr
    second_pid = _owner_pid(root)

    assert second_pid != first_pid
    assert not _is_alive(first_pid)
    assert _is_alive(second_pid)
    down = _run(root, environment, "down")
    assert down.returncode == 0, down.stderr
    assert not _is_alive(second_pid)


def test_stale_owner_never_signals_an_unrelated_process(launcher) -> None:
    root, _config, _compose_log, _worker_log, _worker_args, environment = launcher
    unrelated = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        stat = Path(f"/proc/{unrelated.pid}/stat").read_text(encoding="utf-8")
        start_time = stat.rsplit(") ", 1)[1].split()[19]
        runtime = root / ".runtime"
        runtime.mkdir()
        (runtime / "prod-worker.owner").write_text(
            f"pid={unrelated.pid}\nstart_time={start_time}\ntoken=wrong-token\n",
            encoding="utf-8",
        )

        down = _run(root, environment, "down")

        assert down.returncode == 0, down.stderr
        assert unrelated.poll() is None
        assert not (runtime / "prod-worker.owner").exists()
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_invalid_configuration_fails_without_starting_a_worker(launcher) -> None:
    root, config, _compose_log, _worker_log, _worker_args, environment = launcher
    config.write_text(
        '{"schema_version":1,"ocr":{"provider":"mineru"}}',
        encoding="utf-8",
    )

    result = _run(root, environment, "up")

    assert result.returncode != 0
    assert "OCR configuration is invalid" in result.stderr
    assert not (root / ".runtime" / "prod-worker.owner").exists()
