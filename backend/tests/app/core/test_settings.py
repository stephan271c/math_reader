from __future__ import annotations

import pytest

from app.core.config import Settings


def test_app_pipeline_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "APP_EXTRACTION_CHUNK_MAX_CHARS",
        "APP_EXTRACTION_CONCURRENCY",
        "APP_EXTRACTION_DELAY_SECONDS",
        "APP_EXTRACTION_DELAY_AFTER_REQUEST",
        "PDF_UPLOAD_MAX_BYTES",
        "APP_EXTRACTION_LLM_API_KEY",
        "APP_EXTRACTION_LLM_MODEL",
        "APP_EXTRACTION_LLM_PROVIDER",
        "APP_EXTRACTION_LLM_BASE_URL",
        "APP_EXTRACTION_LLM_REASONING_EFFORT",
        "APP_RAG_CHUNK_MAX_CHARS",
        "APP_RAG_MIN_CHUNK_CHARS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_extraction_chunk_max_chars == 30_000
    assert settings.app_extraction_concurrency == 1
    assert settings.app_extraction_delay_seconds == 0.0
    assert settings.app_extraction_delay_after_request == 0.0
    assert settings.pdf_upload_max_bytes == 50 * 1024 * 1024
    assert settings.app_extraction_llm_api_key is None
    assert settings.app_extraction_llm_model is None
    assert settings.app_extraction_llm_provider == "openai"
    assert settings.app_extraction_llm_base_url is None
    assert settings.app_extraction_llm_reasoning_effort is None
    assert settings.app_rag_chunk_max_chars == 4_000
    assert settings.app_rag_min_chunk_chars == 1_000


def test_observability_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name in (
        "LOG_LEVEL",
        "REQUEST_TIMING_ENABLED",
        "SLOW_REQUEST_THRESHOLD_MS",
        "DB_LOGGING_ENABLED",
        "OBSERVABILITY_LOG_RETENTION_DAYS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.log_level == "INFO"
    assert settings.request_timing_enabled is True
    assert settings.slow_request_threshold_ms == 1000
    assert settings.db_logging_enabled is True
    assert settings.observability_log_retention_days == 30


def test_observability_settings_use_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("REQUEST_TIMING_ENABLED", "false")
    monkeypatch.setenv("SLOW_REQUEST_THRESHOLD_MS", "250")
    monkeypatch.setenv("DB_LOGGING_ENABLED", "false")
    monkeypatch.setenv("OBSERVABILITY_LOG_RETENTION_DAYS", "14")

    settings = Settings(_env_file=None)

    assert settings.log_level == "DEBUG"
    assert settings.request_timing_enabled is False
    assert settings.slow_request_threshold_ms == 250
    assert settings.db_logging_enabled is False
    assert settings.observability_log_retention_days == 14


@pytest.mark.parametrize("env_value", ["", "none", "null", "None", "NULL"])
def test_observability_retention_can_be_disabled_from_env(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv("OBSERVABILITY_LOG_RETENTION_DAYS", env_value)

    settings = Settings(_env_file=None)

    assert settings.observability_log_retention_days is None


def test_app_pipeline_settings_use_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_EXTRACTION_CHUNK_MAX_CHARS", "12000")
    monkeypatch.setenv("APP_EXTRACTION_CONCURRENCY", "2")
    monkeypatch.setenv("APP_EXTRACTION_DELAY_SECONDS", "1.5")
    monkeypatch.setenv("APP_EXTRACTION_DELAY_AFTER_REQUEST", "0.25")
    monkeypatch.setenv("PDF_UPLOAD_MAX_BYTES", "2048")
    monkeypatch.setenv("APP_EXTRACTION_LLM_API_KEY", "env-key")
    monkeypatch.setenv("APP_EXTRACTION_LLM_MODEL", "env-model")
    monkeypatch.setenv("APP_EXTRACTION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("APP_EXTRACTION_LLM_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("APP_EXTRACTION_LLM_REASONING_EFFORT", "medium")
    monkeypatch.setenv("APP_RAG_CHUNK_MAX_CHARS", "5000")
    monkeypatch.setenv("APP_RAG_MIN_CHUNK_CHARS", "1250")

    settings = Settings(_env_file=None)

    assert settings.app_extraction_chunk_max_chars == 12_000
    assert settings.app_extraction_concurrency == 2
    assert settings.app_extraction_delay_seconds == 1.5
    assert settings.app_extraction_delay_after_request == 0.25
    assert settings.pdf_upload_max_bytes == 2048
    assert settings.app_extraction_llm_api_key == "env-key"
    assert settings.app_extraction_llm_model == "env-model"
    assert settings.app_extraction_llm_provider == "openrouter"
    assert settings.app_extraction_llm_base_url == "https://env.test/v1"
    assert settings.app_extraction_llm_reasoning_effort == "medium"
    assert settings.app_rag_chunk_max_chars == 5_000
    assert settings.app_rag_min_chunk_chars == 1_250
