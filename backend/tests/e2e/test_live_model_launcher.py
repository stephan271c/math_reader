from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

from tests.safety import TEST_SUBPROCESS_TIMEOUT_SECONDS, sanitized_subprocess_env


pytestmark = [pytest.mark.domain, pytest.mark.fast]

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
FRONTEND_ROOT = REPOSITORY_ROOT / "frontend"
LAUNCHER = FRONTEND_ROOT / "scripts" / "run-e2e-live-models-bounded.sh"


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
