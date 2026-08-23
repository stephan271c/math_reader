from __future__ import annotations

from uuid import uuid4

import pytest

from app.ingestion.extraction_config_handoff import (
    EnvironmentExtractionConfigReference,
    ModelExtractionConfigReference,
    parse_extraction_config_reference,
    reference_from_resolved_config,
)
from app.ingestion.schemas import ResolvedExtractionPipelineConfig


def test_registry_handoff_contains_only_compact_non_secret_identity() -> None:
    model_id = uuid4()
    reference = reference_from_resolved_config(
        ResolvedExtractionPipelineConfig(
            api_key="never-queue-this-secret",
            model="remote-model-name",
            provider="openai",
            adapter_family="openai",
            base_url="https://provider.test/v1",
            chunk_limit=12_345,
            reasoning_effort="medium",
            source="registry",
            model_id=model_id,
            provider_id=uuid4(),
        )
    )

    assert isinstance(reference, ModelExtractionConfigReference)
    assert reference.to_task_arg() == {
        "variant": "model",
        "model_id": str(model_id),
        "chunk_limit": 12_345,
        "reasoning_effort": "medium",
    }
    serialized = repr(reference.to_task_arg())
    assert "never-queue-this-secret" not in serialized
    assert "remote-model-name" not in serialized
    assert "provider.test" not in serialized


def test_environment_handoff_is_an_explicit_variant() -> None:
    reference = reference_from_resolved_config(
        ResolvedExtractionPipelineConfig(
            api_key="environment-secret",
            model="environment-model",
            provider="openai",
            adapter_family="openai",
            base_url="https://environment.test/v1",
            chunk_limit=9_000,
            source="environment",
        )
    )

    assert isinstance(reference, EnvironmentExtractionConfigReference)
    assert reference.to_task_arg() == {
        "variant": "environment",
        "execution": {
            "provider_slug": "openai",
            "remote_model_id": "environment-model",
            "adapter_family": "openai",
            "base_url": "https://environment.test/v1",
            "reasoning_effort": None,
        },
        "chunk_limit": 9_000,
    }
    assert "environment-secret" not in repr(reference.to_task_arg())


@pytest.mark.parametrize(
    "extra_field",
    ["api_key", "provider", "model", "base_url", "request"],
)
def test_task_reference_rejects_route_bags_and_secrets(extra_field: str) -> None:
    payload: dict[str, object] = {
        "variant": "model",
        "model_id": str(uuid4()),
        "chunk_limit": 10_000,
        "reasoning_effort": None,
        extra_field: "forbidden",
    }

    with pytest.raises(ValueError, match="unsupported fields"):
        parse_extraction_config_reference(payload)


def test_legacy_environment_handoff_cannot_reresolve_changed_route_facts() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        parse_extraction_config_reference(
            {
                "variant": "environment",
                "chunk_limit": 10_000,
            }
        )
