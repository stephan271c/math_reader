from __future__ import annotations

import os
import socket

import pytest

from app.core.config import get_settings
from tests.app.db.migration_test_support import migration_database
from tests.safety import (
    HERMETIC_DATABASE_URL,
    INVALID_CREDENTIAL,
    NetworkAccessDenied,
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
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "settings-leak.sqlite3"):
        assert get_settings().database_url.endswith("settings-leak.sqlite3")

    assert get_settings().database_url == HERMETIC_DATABASE_URL


def test_sanitized_subprocess_environment_has_allowlist_and_offline_policy() -> None:
    env = sanitized_subprocess_env({"PYTHONPATH": "isolated-test-path"})

    assert env["PYTHONPATH"] == "isolated-test-path"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["OPENAI_API_KEY"] == INVALID_CREDENTIAL
    assert "GITHUB_TOKEN" not in env
    assert set(env).isdisjoint({"AWS_PROFILE", "NETRC"})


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
