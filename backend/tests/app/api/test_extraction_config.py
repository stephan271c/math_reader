from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
)


def test_extraction_request_accepts_browser_owned_options() -> None:
    assert ExtractionPipelineConfig(chunk_limit=12_000, concurrency=4).model_dump() == {
        "chunk_limit": 12_000,
        "concurrency": 4,
    }


@pytest.mark.parametrize("concurrency", [0, -1, 1.5])
def test_extraction_request_rejects_invalid_concurrency(concurrency) -> None:
    with pytest.raises(ValidationError):
        ExtractionPipelineConfig(concurrency=concurrency)


@pytest.mark.parametrize(
    "field",
    ["api_key", "model", "provider", "base_url", "reasoning_effort"],
)
def test_extraction_request_rejects_provider_route_and_secret_fields(
    field: str,
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ExtractionPipelineConfig.model_validate({field: "forbidden"})


def test_resolved_extraction_secret_is_execution_only_and_never_serialized() -> None:
    sentinel = "sentinel-extraction-credential"
    config = ResolvedExtractionPipelineConfig(
        api_key=sentinel,
        provider_slug="openai",
        model="remote-model",
        provider="openai",
        base_url="https://provider.example/v1",
        api_protocol="chat_completions",
        chunk_limit=10_000,
        concurrency=4,
    )

    assert config.api_key == sentinel
    assert sentinel not in repr(config)
    assert sentinel not in str(config)
    assert sentinel not in config.model_dump().values()
    assert "api_key" not in config.model_dump()
    assert "api_key" not in config.model_dump(mode="json")
    assert sentinel not in config.model_dump_json()


def test_resolved_extraction_validation_errors_hide_the_credential_input() -> None:
    sentinel = "sentinel-invalid-config-credential"

    with pytest.raises(ValidationError) as error:
        ResolvedExtractionPipelineConfig.model_validate(
            {
                "api_key": sentinel,
                "model": "remote-model",
                "provider": "openai",
                "base_url": "https://provider.example/v1",
                "chunk_limit": 0,
            }
        )

    assert sentinel not in str(error.value)
    assert sentinel not in repr(error.value)
