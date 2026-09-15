from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import shutil

import pytest

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


pytestmark = pytest.mark.toolchain

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
FRONTEND_ROOT = REPOSITORY_ROOT / "frontend"
LAUNCHER = FRONTEND_ROOT / "scripts" / "run-e2e-live-models-bounded.sh"


@pytest.mark.parametrize(
    ("test_status", "cleanup_status", "expected_status"),
    [(0, 0, 0), (17, 0, 17), (0, 1, 1), (17, 1, 17)],
)
def test_exit_trap_cleans_before_shutdown_and_retains_failed_manifest(
    tmp_path: Path, test_status: int, cleanup_status: int, expected_status: int
) -> None:
    # Exercise the actual wrapper's EXIT trap with no Docker or provider calls.
    # Stop before startup, after the real trap and cleanup functions are defined.
    setup = LAUNCHER.read_text().split("\nverify_redaction\n", 1)[0]
    setup = setup.replace(
        'repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"',
        f'repository_root="{REPOSITORY_ROOT}"',
    )
    activate = tmp_path / ".venv" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text(":\n")
    fake_uv = tmp_path / "uv"
    fake_uv.write_text(
        "#!/bin/sh\n"
        'kill -0 "$TEST_STACK_PID" || exit 99\n'
        'printf "%s\\n" "$*" > "$TEST_COMMAND_LOG"\n'
        f'if [ {cleanup_status} -eq 0 ]; then : > "$LIVE_MODEL_PROJECT_MANIFEST"; fi\n'
        f"exit {cleanup_status}\n"
    )
    fake_uv.chmod(0o755)
    fake_pnpm = tmp_path / "pnpm"
    fake_pnpm.write_text("#!/bin/sh\nexit 0\n")
    fake_pnpm.chmod(0o755)
    runtime_record = tmp_path / "runtime-path.txt"
    command_log = tmp_path / "cleanup-command.txt"
    environment = sanitized_subprocess_env()
    environment.update(
        MATH_READER_RUN_LIVE_MODEL_E2E="1",
        PATH=f"{tmp_path}{os.pathsep}{environment['PATH']}",
        TEST_COMMAND_LOG=str(command_log),
    )
    script = (
        setup
        + f'''
backend_root="{tmp_path}"
app_origin=http://127.0.0.1:3102
api_origin=http://127.0.0.1:8102
printf '%s' "$runner_runtime" > "{runtime_record}"
printf 'owned project\\n' > "$LIVE_MODEL_PROJECT_MANIFEST"
printf 'raw provider log\\n' > "$launcher_output"
sleep 30 &
stack_pid=$!
export TEST_STACK_PID="$stack_pid"
exit {test_status}
'''
    )
    result = subprocess.run(
        ["bash"],
        input=script,
        capture_output=True,
        text=True,
        cwd=FRONTEND_ROOT,
        env=environment,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )
    runtime = Path(runtime_record.read_text())
    try:
        assert result.returncode == expected_status, result.stderr
        assert "tests.e2e.live_model_cleanup" in command_log.read_text()
        assert "--api-origin http://127.0.0.1:8102" in command_log.read_text()
        if cleanup_status:
            assert "Retained manifest:" in result.stderr
            assert [path.name for path in runtime.iterdir()] == ["projects.txt"]
            assert (runtime / "projects.txt").read_text() == "owned project\n"
        else:
            assert not runtime.exists()
    finally:
        if runtime.exists():
            shutil.rmtree(runtime)


def test_launcher_refuses_ambient_repository_compose_services(
    tmp_path: Path,
) -> None:
    command_log = tmp_path / "docker-commands.log"
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> {command_log}\n"
        'case "$*" in\n'
        '  *"ps --status running --quiet"*) echo ambient-container; exit 0 ;;\n'
        "esac\n"
        "exit 97\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    fake_pnpm = tmp_path / "pnpm"
    fake_pnpm.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_pnpm.chmod(0o755)
    environment = sanitized_subprocess_env()
    environment.update(
        {
            "MATH_READER_RUN_LIVE_MODEL_E2E": "1",
            "PATH": f"{tmp_path}{os.pathsep}{environment['PATH']}",
        }
    )

    result = subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=FRONTEND_ROOT,
        capture_output=True,
        env=environment,
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert result.returncode == 2
    assert "already has running services" in result.stderr
    commands = command_log.read_text(encoding="utf-8").splitlines()
    assert len(commands) == 1
    assert "--profile * ps --status running --quiet" in commands[0]
    assert not any(" up " in command or " down" in command for command in commands)


def test_default_and_ci_commands_cannot_discover_live_scenarios() -> None:
    package = json.loads((FRONTEND_ROOT / "package.json").read_text(encoding="utf-8"))
    default_commands = [
        package["scripts"][name] for name in ("test", "test:e2e", "test:e2e:ci:bounded")
    ]
    default_config = (FRONTEND_ROOT / "playwright.config.ts").read_text(
        encoding="utf-8"
    )
    live_config = (FRONTEND_ROOT / "playwright.live-models.config.ts").read_text(
        encoding="utf-8"
    )
    live_spec = (FRONTEND_ROOT / "tests" / "live-model-tools.spec.ts").read_text(
        encoding="utf-8"
    )
    launcher = LAUNCHER.read_text(encoding="utf-8")

    assert all("live-model" not in command for command in default_commands)
    assert "(production-full-stack|live-model-tools)" in default_config
    assert "MATH_READER_RUN_LIVE_MODEL_E2E" in live_config
    assert "process.env.CI || process.env.GITHUB_ACTIONS" in live_config
    assert "retries: 0" in live_config
    assert "workers: 1" in live_config
    assert 'mode: "serial"' in live_spec
    assert "retries: 0" in live_spec
    assert 'if [ -n "${CI:-}" ] || [ -n "${GITHUB_ACTIONS:-}" ]' in launcher
    assert "LLM_RETRIES_AFTER_INITIAL" not in launcher
    assert '"event":"chat\\.(provider_retry|stream)"' in launcher
    assert '"outcome":"transient_same_route"' in launcher
    assert '"outcome":"protocol_correction"' in launcher
    assert '"outcome":"failed"' in launcher
    assert '"$destination/chat-diagnostics.log"' in launcher
    assert '"$destination/$(basename "$source_log")"' not in launcher
