from __future__ import annotations

import pytest

from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, Settings
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)


def test_document_pipeline_queue_name_is_hardcoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OCR_QUEUE_NAME", "legacy.queue")
    monkeypatch.setenv("DOCUMENT_PIPELINE_QUEUE_NAME", "pipeline.queue")

    settings = Settings(_env_file=None)

    assert DOCUMENT_PIPELINE_QUEUE_NAME == "math_reader.ocr"
    assert not hasattr(settings, "document_pipeline_queue_name")
    assert not hasattr(settings, "ocr_queue_name")
    assert not hasattr(settings, "worker_queue_name")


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


def test_resolve_extraction_config_returns_none_without_credentials() -> None:
    assert (
        resolve_extraction_pipeline_config(None, settings=Settings(_env_file=None))
        is None
    )


def test_resolve_extraction_config_uses_env_only() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
    )

    resolved = resolve_extraction_pipeline_config(None, settings=settings)

    assert resolved is not None
    assert resolved.source == "environment"
    assert resolved.handoff == "environment"
    assert resolved.model_dump() == {
        "api_key": "env-key",
        "model": "env-model",
        "provider": "openrouter",
        "base_url": "https://env.test/v1",
        "chunk_limit": 30_000,
        "reasoning_effort": None,
    }


def test_resolve_extraction_config_rejects_partial_env_config() -> None:
    with pytest.raises(ValueError, match="base_url"):
        resolve_extraction_pipeline_config(
            None,
            settings=Settings(
                _env_file=None,
                app_extraction_llm_api_key="env-key",
                app_extraction_llm_model="env-model",
            ),
        )


def test_resolve_extraction_config_does_not_merge_missing_model_from_env() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
    )

    with pytest.raises(ValueError, match="model"):
        resolve_extraction_pipeline_config(
            ExtractionPipelineConfig(
                api_key="user-key",
                base_url="https://user.test/v1",
                chunk_limit=12_000,
            ),
            settings=settings,
        )


def test_resolve_extraction_config_does_not_merge_missing_base_url_from_env() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
    )

    with pytest.raises(ValueError, match="base_url"):
        resolve_extraction_pipeline_config(
            ExtractionPipelineConfig(api_key="user-key", model="user-model"),
            settings=settings,
        )


def test_resolve_extraction_config_uses_env_with_request_chunk_limit() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
    )

    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(chunk_limit=12_000),
        settings=settings,
    )

    assert resolved is not None
    assert resolved.source == "environment"
    assert resolved.handoff == "database"
    assert resolved.model_dump() == {
        "api_key": "env-key",
        "model": "env-model",
        "provider": "openrouter",
        "base_url": "https://env.test/v1",
        "chunk_limit": 12_000,
        "reasoning_effort": None,
    }


def test_resolve_extraction_config_rejects_chunk_limit_without_credentials() -> None:
    with pytest.raises(ValueError, match="api_key"):
        resolve_extraction_pipeline_config(
            ExtractionPipelineConfig(chunk_limit=12_000),
            settings=Settings(_env_file=None),
        )


def test_resolve_extraction_config_uses_frontend_only() -> None:
    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(
            api_key="user-key",
            model="user-model",
            provider="openrouter",
            base_url="https://user.test/v1",
        ),
        settings=Settings(_env_file=None),
    )

    assert resolved is not None
    assert resolved.source == "request"
    assert resolved.handoff == "database"
    assert resolved.model_dump() == {
        "api_key": "user-key",
        "model": "user-model",
        "provider": "openrouter",
        "base_url": "https://user.test/v1",
        "chunk_limit": 30_000,
        "reasoning_effort": None,
    }


def test_resolve_extraction_config_defaults_omitted_frontend_provider_to_openai() -> (
    None
):
    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(
            api_key="user-key",
            model="user-model",
            base_url="https://user.test/v1",
        ),
        settings=Settings(_env_file=None),
    )

    assert resolved is not None
    assert resolved.handoff == "database"
    assert resolved.model_dump() == {
        "api_key": "user-key",
        "model": "user-model",
        "provider": "openai",
        "base_url": "https://user.test/v1",
        "chunk_limit": 30_000,
        "reasoning_effort": None,
    }


def test_resolve_extraction_config_uses_request_reasoning_effort() -> None:
    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(
            api_key="user-key",
            model="user-model",
            provider="openrouter",
            base_url="https://user.test/v1",
            reasoning_effort="high",
        ),
        settings=Settings(
            _env_file=None,
            app_extraction_llm_reasoning_effort="low",
        ),
    )

    assert resolved is not None
    assert resolved.reasoning_effort == "high"


def test_resolve_extraction_config_uses_request_reasoning_over_env() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
        app_extraction_llm_reasoning_effort="medium",
    )

    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(reasoning_effort="none"),
        settings=settings,
    )

    assert resolved is not None
    assert resolved.handoff == "database"
    assert resolved.model_dump() == {
        "api_key": "env-key",
        "model": "env-model",
        "provider": "openrouter",
        "base_url": "https://env.test/v1",
        "chunk_limit": 30_000,
        "reasoning_effort": "none",
    }


def test_resolve_extraction_config_uses_env_reasoning_default() -> None:
    settings = Settings(
        _env_file=None,
        app_extraction_llm_api_key="env-key",
        app_extraction_llm_model="env-model",
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_base_url="https://env.test/v1",
        app_extraction_llm_reasoning_effort="medium",
    )

    resolved = resolve_extraction_pipeline_config(None, settings=settings)

    assert resolved is not None
    assert resolved.handoff == "environment"
    assert resolved.reasoning_effort == "medium"


def test_resolve_extraction_config_rejects_unknown_reasoning_effort() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        ExtractionPipelineConfig(reasoning_effort="extreme")


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
def test_extraction_config_rejects_legacy_openai_provider_names(provider: str) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        ExtractionPipelineConfig(provider=provider)


def test_resolve_extraction_config_rejects_unfilled_partial_config() -> None:
    with pytest.raises(ValueError, match="base_url"):
        resolve_extraction_pipeline_config(
            ExtractionPipelineConfig(api_key="user-key", model="user-model"),
            settings=Settings(_env_file=None),
        )
