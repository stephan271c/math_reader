from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.document_pipeline.tasks import _build_statement_pipeline_config
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
    parse_extraction_config_reference,
    reference_from_admitted_config,
)
from app.ingestion.schemas import AdmittedExtractionPipelineConfig
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.models import LlmProviderModel
from app.llm_registry.protocol_resolution import ProtocolResolutionError
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
)
from app.llm_registry.service import LlmRegistryService


def test_handoff_contains_only_symbolic_pair_and_request_options() -> None:
    reference = reference_from_admitted_config(
        AdmittedExtractionPipelineConfig(
            remote_model_id="remote-model-name",
            provider_slug="openai",
            api_protocol="chat_completions",
            chunk_limit=12_345,
            concurrency=4,
            reasoning_effort="medium",
            reasoning_control_kind="effort",
        )
    )

    assert reference == ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug="openai",
            remote_model_id="remote-model-name",
        ),
        chunk_limit=12_345,
        concurrency=4,
        api_protocol="chat_completions",
        reasoning_effort="medium",
        reasoning_control_kind="effort",
    )
    assert reference.to_task_arg() == {
        "provider_slug": "openai",
        "remote_model_id": "remote-model-name",
        "api_protocol": "chat_completions",
        "reasoning_effort": "medium",
        "reasoning_control_kind": "effort",
        "chunk_limit": 12_345,
        "concurrency": 4,
    }
    assert set(reference.to_task_arg()) == {
        "provider_slug",
        "remote_model_id",
        "api_protocol",
        "reasoning_effort",
        "reasoning_control_kind",
        "chunk_limit",
        "concurrency",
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
        "api_protocol": "chat_completions",
        "chunk_limit": 10_000,
        "reasoning_effort": None,
        "reasoning_control_kind": None,
        extra_field: "forbidden",
    }

    with pytest.raises(ValueError, match="unsupported fields"):
        parse_extraction_config_reference(payload)


@pytest.mark.parametrize(
    "missing",
    [
        "provider_slug",
        "remote_model_id",
        "api_protocol",
        "reasoning_control_kind",
    ],
)
def test_current_reference_fields_are_required(missing: str) -> None:
    payload: dict[str, object] = {
        "provider_slug": "openai",
        "remote_model_id": "gpt-test",
        "api_protocol": "chat_completions",
        "chunk_limit": 10_000,
        "reasoning_effort": None,
        "reasoning_control_kind": None,
    }
    del payload[missing]

    with pytest.raises(ValueError, match="missing required fields"):
        parse_extraction_config_reference(payload)


@pytest.mark.parametrize("chunk_limit", [0, -1, True, 1.5, "100", None])
def test_task_reference_rejects_invalid_chunk_limits(chunk_limit: object) -> None:
    with pytest.raises(ValueError, match="chunk_limit must be positive"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "model",
                "api_protocol": "chat_completions",
                "chunk_limit": chunk_limit,
                "reasoning_effort": None,
                "reasoning_control_kind": None,
            }
        )


@pytest.mark.parametrize("concurrency", [0, -1, True, 1.5, "4"])
def test_task_reference_rejects_invalid_concurrency(concurrency: object) -> None:
    with pytest.raises(ValueError, match="concurrency must be positive"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "model",
                "api_protocol": "chat_completions",
                "chunk_limit": 100,
                "reasoning_effort": None,
                "reasoning_control_kind": None,
                "concurrency": concurrency,
            }
        )


@pytest.mark.parametrize("reasoning_effort", ["future", True, [], 1])
def test_task_reference_rejects_unknown_reasoning_effort(
    reasoning_effort: object,
) -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "model",
                "api_protocol": "chat_completions",
                "chunk_limit": 100,
                "reasoning_effort": reasoning_effort,
                "reasoning_control_kind": "effort",
            }
        )


@pytest.mark.parametrize("reasoning_effort", ["none", "default"])
def test_toggle_reference_round_trip_preserves_captured_effort(
    reasoning_effort: str,
) -> None:
    reference = reference_from_admitted_config(
        AdmittedExtractionPipelineConfig(
            provider_slug="openai",
            remote_model_id="toggle-model",
            api_protocol="responses",
            chunk_limit=100,
            concurrency=1,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind="toggle",
        )
    )
    assert reference.reasoning_effort == reasoning_effort
    assert parse_extraction_config_reference(reference.to_task_arg()) == reference


def test_new_reference_rejects_unknown_protocol() -> None:
    with pytest.raises(ValueError, match="API protocol must be"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "future-model",
                "api_protocol": "future_protocol",
                "chunk_limit": 10_000,
                "reasoning_effort": None,
                "reasoning_control_kind": None,
            }
        )


def test_new_reference_rejects_unknown_reasoning_control_kind() -> None:
    with pytest.raises(ValueError, match="reasoning control kind"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "future-model",
                "api_protocol": "responses",
                "chunk_limit": 10_000,
                "reasoning_effort": "medium",
                "reasoning_control_kind": "future-control",
            }
        )


def test_new_reference_rejects_effort_incompatible_with_toggle_control() -> None:
    with pytest.raises(ValueError, match="Thinking toggles"):
        parse_extraction_config_reference(
            {
                "provider_slug": "openai",
                "remote_model_id": "toggle-model",
                "api_protocol": "chat_completions",
                "chunk_limit": 10_000,
                "reasoning_effort": "medium",
                "reasoning_control_kind": "toggle",
            }
        )


def test_admitted_responses_reference_captures_protocol_before_dispatch() -> None:
    reference = reference_from_admitted_config(
        AdmittedExtractionPipelineConfig(
            provider_slug="openai-compatible",
            remote_model_id="responses/model",
            api_protocol="responses",
            chunk_limit=10_000,
            concurrency=1,
            reasoning_control_kind=None,
        )
    )

    assert reference.api_protocol == "responses"


@pytest.mark.parametrize("concurrency", [None, 4])
async def test_responses_queue_reference_reaches_registry_resolution(
    session_factory,
    monkeypatch,
    concurrency,
) -> None:
    captured: dict[str, object] = {}

    class _Registry:
        def __init__(self, session) -> None:
            del session

        async def resolve_captured_reference(self, model_ref, **kwargs):
            captured.update(model_ref=model_ref, **kwargs)
            return SimpleNamespace(
                api_key="secret",
                remote_model_id=model_ref.remote_model_id,
                provider_slug="opencode",
                base_url="https://responses.example/v1",
                api_protocol="responses",
                reasoning_effort=None,
                reasoning_control_kind=None,
                adapter_family="openai_compatible",
            )

    monkeypatch.setattr(
        "app.ingestion.extraction_config_handoff.LlmTaskRouter",
        _Registry,
    )
    resolver = ExtractionConfigResolver(
        session_factory,
        settings=Settings(_env_file=None, app_extraction_concurrency=2),
    )

    resolved = await resolver.resolve_task_reference(
        {
            "provider_slug": "opencode",
            "remote_model_id": "deleted/responses-model",
            "api_protocol": "responses",
            "reasoning_effort": None,
            "reasoning_control_kind": None,
            "chunk_limit": 10_000,
            **({"concurrency": concurrency} if concurrency is not None else {}),
        },
        document_id=uuid4(),
    )

    assert captured["captured_api_protocol"] == "responses"
    assert captured["captured_reasoning_control_kind"] is None
    assert resolved.api_protocol == "responses"
    assert resolved.provider == "custom_openai"
    assert resolved.concurrency == (2 if concurrency is None else concurrency)
    pipeline = _build_statement_pipeline_config(
        resolved, settings=Settings(_env_file=None, app_extraction_concurrency=9)
    )
    assert pipeline.extraction.concurrency == resolved.concurrency


async def test_captured_extraction_protocol_survives_manual_route_revalidation(
    session_factory,
    monkeypatch,
) -> None:
    async def resolve_candidate_protocol(*, base_url: str, **_kwargs: object) -> str:
        if "invalid" in base_url:
            raise ProtocolResolutionError("candidate route could not be verified")
        return (
            "responses" if base_url.endswith("/responses-api") else "chat_completions"
        )

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_candidate_protocol,
    )
    reference = reference_from_admitted_config(
        AdmittedExtractionPipelineConfig(
            provider_slug="openai-compatible",
            remote_model_id="captured-model",
            api_protocol="chat_completions",
            chunk_limit=10_000,
            concurrency=1,
            reasoning_control_kind=None,
        )
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://manual.example/chat-api",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="captured-model"),
        )
        await service.disable_model("openai-compatible", "captured-model")
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://manual.example/responses-api"),
        )
        await service.enable_model("openai-compatible", "captured-model")
        model = await session.get(
            LlmProviderModel, ("openai-compatible", "captured-model")
        )
        assert model is not None and model.api_protocol == "responses"
        await service.disable_model("openai-compatible", "captured-model")

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=Settings(_env_file=None),
    ).resolve_task_reference(
        reference.to_task_arg(),
        document_id=uuid4(),
    )

    assert resolved.api_protocol == "chat_completions"
