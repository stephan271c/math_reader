from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import warnings

import pytest

from app.core.config import get_settings
from tests.safety import (
    HERMETIC_DATABASE_URL,
    HERMETIC_SYNC_DATABASE_URL,
    INVALID_CREDENTIAL,
    NetworkAccessDenied,
    TEST_SUBPROCESS_TIMEOUT_SECONDS,
    sanitized_subprocess_env,
    test_settings as make_test_settings,
)


def test_ordinary_settings_do_not_read_workspace_credentials() -> None:
    settings = get_settings()

    assert settings.database_url == HERMETIC_DATABASE_URL
    assert settings.llm_api_key == INVALID_CREDENTIAL
    assert not settings.app_extraction_llm_api_key
    assert not settings.ocr_hf_token


def test_test_settings_bypasses_env_file_and_settings_cache() -> None:
    first = make_test_settings(llm_api_key="first-test-value", app_name="First")
    second = make_test_settings(llm_api_key="second-test-value", app_name="Second")

    assert first.app_name == "First"
    assert second.app_name == "Second"
    assert first is not second


def test_migration_database_url_cannot_leak_after_engine_disposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as migration_env:
        migration_env.setenv(
            "DATABASE_URL",
            "postgresql+asyncpg://test:test@127.0.0.1:1/migration_test",
        )
        get_settings.cache_clear()
        assert get_settings().database_url.endswith("/migration_test")

    get_settings.cache_clear()
    assert get_settings().database_url == HERMETIC_DATABASE_URL


def test_sanitized_subprocess_environment_has_allowlist_and_offline_policy() -> None:
    env = sanitized_subprocess_env(
        {
            "ALL_PROXY": "http://override.invalid",
            "AWS_PROFILE": "override-profile-sentinel",
            "DATABASE_URL": "postgresql://override.invalid/test",
            "GITHUB_TOKEN": "override-github-sentinel",
            "HF_HUB_OFFLINE": "0",
            "HTTPS_PROXY": "http://override.invalid",
            "HTTP_PROXY": "http://override.invalid",
            "NETRC": "/override/netrc",
            "NO_PROXY": "override.invalid",
            "OPENAI_API_KEY": "override-credential-sentinel",
            "PYTHONPATH": "isolated-test-path",
            "SYNC_DATABASE_URL": "postgresql://override.invalid/test",
        }
    )

    assert env["PYTHONPATH"] == "isolated-test-path"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["DATABASE_URL"] == HERMETIC_DATABASE_URL
    assert env["SYNC_DATABASE_URL"] == HERMETIC_SYNC_DATABASE_URL
    assert env["HTTP_PROXY"] == "http://127.0.0.1:1"
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:1"
    assert env["ALL_PROXY"] == "http://127.0.0.1:1"
    assert env["NO_PROXY"] == "127.0.0.1,localhost,::1"
    assert env["OPENAI_API_KEY"] == INVALID_CREDENTIAL
    assert "GITHUB_TOKEN" not in env
    assert set(env).isdisjoint({"AWS_PROFILE", "NETRC"})


def test_sanitized_child_removes_sentinel_credentials_and_runs_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    credential_names = (
        "OPENAI_API_KEY",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_PROFILE",
        "NETRC",
    )
    for name in credential_names:
        monkeypatch.setenv(name, f"host-{name.lower()}-sentinel")
    cleanup_marker = tmp_path / "child-cleanup-complete"
    script = """
import atexit
import os
from pathlib import Path

credential_names = (
    "OPENAI_API_KEY",
    "GITHUB_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_PROFILE",
    "NETRC",
)
assert all(not os.environ.get(name) for name in credential_names)
marker = Path(os.environ["CHILD_CLEANUP_MARKER"])
atexit.register(marker.write_text, "complete", encoding="utf-8")
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        env=sanitized_subprocess_env(
            {
                **{
                    name: f"override-{name.lower()}-sentinel"
                    for name in credential_names
                },
                "CHILD_CLEANUP_MARKER": str(cleanup_marker),
            }
        ),
        text=True,
        timeout=TEST_SUBPROCESS_TIMEOUT_SECONDS,
    )

    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""
    assert cleanup_marker.read_text(encoding="utf-8") == "complete"


def test_ordinary_test_cannot_open_external_socket() -> None:
    with socket.socket() as client:
        with pytest.raises(NetworkAccessDenied, match="Network access is disabled"):
            client.connect(("203.0.113.1", 80))


@pytest.mark.loopback
def test_loopback_marker_allows_scoped_local_socket() -> None:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=1) as client:
            connection, _ = server.accept()
            with connection:
                client.sendall(b"ok")
                assert connection.recv(2) == b"ok"


def test_environment_bootstrap_forces_supported_libraries_offline() -> None:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert os.environ["HF_DATASETS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_unhandled_thread_warnings_are_promoted_to_errors(
    pytestconfig: pytest.Config,
) -> None:
    assert "error::pytest.PytestUnhandledThreadExceptionWarning" in pytestconfig.getini(
        "filterwarnings"
    )
    with pytest.raises(pytest.PytestUnhandledThreadExceptionWarning):
        warnings.warn(
            "synthetic unhandled thread warning",
            pytest.PytestUnhandledThreadExceptionWarning,
            stacklevel=1,
        )
