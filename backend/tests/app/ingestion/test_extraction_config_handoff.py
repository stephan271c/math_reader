from __future__ import annotations

from typing import Any, cast
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.core.exceptions import UnprocessableEntityError
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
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
            api_protocol="chat_completions",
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
        api_protocol="chat_completions",
        reasoning_effort="medium",
    )
    assert reference.to_task_arg() == {
        "provider_slug": "openai",
        "remote_model_id": "remote-model-name",
        "api_protocol": "chat_completions",
        "reasoning_effort": "medium",
        "chunk_limit": 12_345,
    }
    assert set(reference.to_task_arg()) == {
        "provider_slug",
        "remote_model_id",
        "api_protocol",
        "reasoning_effort",
        "chunk_limit",
    }
    assert parse_extraction_config_reference(reference.to_task_arg()) == reference


@pytest.mark.parametrize(
    "extra_field",
    [
        "api_key",
        "base_url",
        "adapter_family",
    ],
)
def test_task_reference_rejects_credentials_and_route_authority(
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


def test_legacy_reference_parses_without_inventing_a_protocol() -> None:
    reference = parse_extraction_config_reference(
        {
            "provider_slug": "openai",
            "remote_model_id": "legacy-model",
            "chunk_limit": 10_000,
            "reasoning_effort": None,
        }
    )

    assert reference.api_protocol is None
    assert "api_protocol" not in reference.to_task_arg()


def test_new_reference_rejects_unknown_protocol() -> None:
    with pytest.raises(ValueError, match="API protocol must be"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "future-model",
                "api_protocol": "future_protocol",
                "chunk_limit": 10_000,
                "reasoning_effort": None,
            }
        )


def test_admitted_responses_reference_is_rejected_before_dispatch() -> None:
    with pytest.raises(
        UnprocessableEntityError,
        match="supports only Chat Completions models",
    ):
        reference_from_admitted_config(
            AdmittedExtractionPipelineConfig(
                provider_slug="openai-compatible",
                remote_model_id="responses/model",
                api_protocol="responses",
                chunk_limit=10_000,
            )
        )


async def test_responses_queue_reference_is_rejected_before_registry_resolution() -> (
    None
):
    resolver = ExtractionConfigResolver(
        cast(Any, None),
        settings=Settings(_env_file=None),
    )

    with pytest.raises(
        UnprocessableEntityError,
        match="API protocol 'responses' is unsupported",
    ):
        await resolver.resolve_task_reference(
            {
                "provider_slug": "openai-compatible",
                "remote_model_id": "deleted/responses-model",
                "api_protocol": "responses",
                "reasoning_effort": None,
                "chunk_limit": 10_000,
            },
            document_id=uuid4(),
        )
