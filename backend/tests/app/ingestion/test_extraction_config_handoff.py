from __future__ import annotations

import pytest

from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    parse_extraction_config_reference,
    reference_from_admitted_config,
)
from app.ingestion.schemas import AdmittedExtractionPipelineConfig
from app.llm_registry.contracts import ProviderModelRef


def test_handoff_contains_only_symbolic_pair_and_request_options() -> None:
    reference = reference_from_admitted_config(
        AdmittedExtractionPipelineConfig(
            remote_model_id="remote-model-name",
            provider_slug="openai",
            chunk_limit=12_345,
            reasoning_effort="medium",
        )
    )

    assert reference == ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug="openai",
            remote_model_id="remote-model-name",
        ),
        chunk_limit=12_345,
        reasoning_effort="medium",
    )
    assert reference.to_task_arg() == {
        "provider_slug": "openai",
        "remote_model_id": "remote-model-name",
        "reasoning_effort": "medium",
        "chunk_limit": 12_345,
    }
    assert set(reference.to_task_arg()) == {
        "provider_slug",
        "remote_model_id",
        "reasoning_effort",
        "chunk_limit",
    }


@pytest.mark.parametrize(
    "extra_field",
    [
        "api_key",
        "base_url",
        "adapter_family",
        "model_id",
        "variant",
        "execution",
    ],
)
def test_task_reference_rejects_route_bags_secrets_and_old_variants(
    extra_field: str,
) -> None:
    payload: dict[str, object] = {
        "provider_slug": "openai",
        "remote_model_id": "gpt-test",
        "chunk_limit": 10_000,
        "reasoning_effort": None,
        extra_field: "forbidden",
    }

    with pytest.raises(ValueError, match="unsupported fields"):
        parse_extraction_config_reference(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "variant": "model",
            "model_id": "a8d164d0-7e2e-49b3-81aa-f32b520007ad",
            "chunk_limit": 10_000,
            "reasoning_effort": None,
        },
        {
            "variant": "environment",
            "execution": {
                "provider_slug": "openai",
                "remote_model_id": "gpt-test",
            },
            "chunk_limit": 10_000,
        },
    ],
)
def test_old_reference_variants_are_not_compatibility_inputs(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        parse_extraction_config_reference(payload)


@pytest.mark.parametrize("missing", ["provider_slug", "remote_model_id"])
def test_symbolic_pair_is_required(missing: str) -> None:
    payload: dict[str, object] = {
        "provider_slug": "openai",
        "remote_model_id": "gpt-test",
        "chunk_limit": 10_000,
        "reasoning_effort": None,
    }
    del payload[missing]

    with pytest.raises(ValueError, match="missing required fields"):
        parse_extraction_config_reference(payload)
