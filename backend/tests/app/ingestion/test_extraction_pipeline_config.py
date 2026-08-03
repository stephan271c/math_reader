from __future__ import annotations

import pytest

from app.core.config import Settings
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)


COMPLETE_ENV_CONFIG = {
    "app_extraction_llm_api_key": "env-key",
    "app_extraction_llm_model": "env-model",
    "app_extraction_llm_provider": "openrouter",
    "app_extraction_llm_base_url": "https://env.test/v1",
}


def extraction_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_resolve_extraction_config_returns_none_without_credentials() -> None:
    assert (
        resolve_extraction_pipeline_config(None, settings=extraction_settings()) is None
    )


@pytest.mark.parametrize(
    ("config", "settings", "expected_source", "expected_handoff", "expected_dump"),
    [
        pytest.param(
            None,
            extraction_settings(**COMPLETE_ENV_CONFIG),
            "environment",
            "environment",
            {
                "api_key": "env-key",
                "model": "env-model",
                "provider": "openrouter",
                "base_url": "https://env.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": None,
            },
            id="env-only",
        ),
        pytest.param(
            ExtractionPipelineConfig(chunk_limit=12_000),
            extraction_settings(**COMPLETE_ENV_CONFIG),
            "environment",
            "database",
            {
                "api_key": "env-key",
                "model": "env-model",
                "provider": "openrouter",
                "base_url": "https://env.test/v1",
                "chunk_limit": 12_000,
                "reasoning_effort": None,
            },
            id="env-with-request-chunk-limit",
        ),
        pytest.param(
            ExtractionPipelineConfig(api_key="user-key"),
            extraction_settings(**COMPLETE_ENV_CONFIG),
            "request",
            "database",
            {
                "api_key": "user-key",
                "model": "env-model",
                "provider": "openrouter",
                "base_url": "https://env.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": None,
            },
            id="single-request-api-key-delta-merges-effective-defaults",
        ),
        pytest.param(
            ExtractionPipelineConfig(
                api_key="user-key",
                model="user-model",
                provider="openrouter",
                base_url="https://user.test/v1",
            ),
            extraction_settings(),
            "request",
            "database",
            {
                "api_key": "user-key",
                "model": "user-model",
                "provider": "openrouter",
                "base_url": "https://user.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": None,
            },
            id="request-only",
        ),
        pytest.param(
            ExtractionPipelineConfig(
                api_key="user-key",
                model="user-model",
                base_url="https://user.test/v1",
            ),
            extraction_settings(),
            "request",
            "database",
            {
                "api_key": "user-key",
                "model": "user-model",
                "provider": "openai",
                "base_url": "https://user.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": None,
            },
            id="request-defaults-provider",
        ),
        pytest.param(
            ExtractionPipelineConfig(
                api_key="user-key",
                model="user-model",
                provider="openrouter",
                base_url="https://user.test/v1",
                reasoning_effort="high",
            ),
            extraction_settings(app_extraction_llm_reasoning_effort="low"),
            "request",
            "database",
            {
                "api_key": "user-key",
                "model": "user-model",
                "provider": "openrouter",
                "base_url": "https://user.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": "high",
            },
            id="request-reasoning-over-settings",
        ),
        pytest.param(
            ExtractionPipelineConfig(reasoning_effort="none"),
            extraction_settings(
                **COMPLETE_ENV_CONFIG,
                app_extraction_llm_reasoning_effort="medium",
            ),
            "environment",
            "database",
            {
                "api_key": "env-key",
                "model": "env-model",
                "provider": "openrouter",
                "base_url": "https://env.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": "none",
            },
            id="request-reasoning-over-env",
        ),
        pytest.param(
            None,
            extraction_settings(
                **COMPLETE_ENV_CONFIG,
                app_extraction_llm_reasoning_effort="medium",
            ),
            "environment",
            "environment",
            {
                "api_key": "env-key",
                "model": "env-model",
                "provider": "openrouter",
                "base_url": "https://env.test/v1",
                "chunk_limit": 30_000,
                "reasoning_effort": "medium",
            },
            id="env-reasoning-default",
        ),
    ],
)
def test_resolve_extraction_config_success_cases(
    config: ExtractionPipelineConfig | None,
    settings: Settings,
    expected_source: str,
    expected_handoff: str,
    expected_dump: dict[str, object],
) -> None:
    resolved = resolve_extraction_pipeline_config(config, settings=settings)

    assert resolved is not None
    assert resolved.source == expected_source
    assert resolved.handoff == expected_handoff
    assert resolved.model_dump() == expected_dump


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(ExtractionPipelineConfig(), id="empty-object"),
        pytest.param(
            ExtractionPipelineConfig(chunk_limit=30_000),
            id="configured-chunk-limit",
        ),
        pytest.param(
            ExtractionPipelineConfig(provider="openrouter"),
            id="configured-provider",
        ),
        pytest.param(
            ExtractionPipelineConfig(
                api_key="env-key",
                model="env-model",
                provider="openrouter",
                base_url="https://env.test/v1",
                chunk_limit=30_000,
            ),
            id="complete-effective-config",
        ),
    ],
)
def test_equal_to_effective_defaults_use_environment_handoff(
    config: ExtractionPipelineConfig,
) -> None:
    resolved = resolve_extraction_pipeline_config(
        config,
        settings=extraction_settings(**COMPLETE_ENV_CONFIG),
    )

    assert resolved is not None
    assert resolved.source == "environment"
    assert resolved.handoff == "environment"


def test_equal_to_unconfigured_backend_defaults_need_no_credentials() -> None:
    resolved = resolve_extraction_pipeline_config(
        ExtractionPipelineConfig(provider="openai", chunk_limit=41_000),
        settings=extraction_settings(
            app_extraction_llm_provider=None,
            app_extraction_chunk_max_chars=41_000,
        ),
    )

    assert resolved is None


@pytest.mark.parametrize(
    ("config", "settings", "match"),
    [
        pytest.param(
            None,
            extraction_settings(
                app_extraction_llm_api_key="env-key",
                app_extraction_llm_model="env-model",
            ),
            "base_url",
            id="partial-env",
        ),
        pytest.param(
            ExtractionPipelineConfig(chunk_limit=12_000),
            extraction_settings(),
            "api_key",
            id="chunk-limit-without-credentials",
        ),
        pytest.param(
            ExtractionPipelineConfig(api_key="user-key", model="user-model"),
            extraction_settings(),
            "base_url",
            id="unfilled-request-config",
        ),
    ],
)
def test_resolve_extraction_config_rejects_partial_configs(
    config: ExtractionPipelineConfig | None,
    settings: Settings,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_extraction_pipeline_config(config, settings=settings)


def test_extraction_config_rejects_unknown_reasoning_effort() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        ExtractionPipelineConfig(reasoning_effort="extreme")


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
def test_extraction_config_rejects_legacy_openai_provider_names(provider: str) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        ExtractionPipelineConfig(provider=provider)
