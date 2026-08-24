from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from app.core.config import get_settings
from app.ingestion.extraction_config_handoff import (
    EmergencyExtractionExecutionConfig,
    EnvironmentExtractionConfigReference,
    ExtractionConfigResolver,
    ModelExtractionConfigReference,
)
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
)
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.secret_store import LlmApiKeySecretStore


async def test_worker_resolves_current_secret_from_compact_model_identity(
    session_factory,
) -> None:
    model_id = uuid4()
    async with session_factory() as session:
        provider = await session.scalar(
            select(LlmProvider).where(LlmProvider.slug == "openai")
        )
        assert provider is not None
        assert provider.default_base_url is not None
        provider_id = provider.id
        secrets = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
        connection = await session.get(LlmProviderConnection, provider_id)
        if connection is None:
            connection = LlmProviderConnection(
                provider_id=provider_id,
                base_url_override=None,
                api_key_ciphertext=secrets.seal(
                    ApiKeySecret("first-secret")
                ).storage_value(),
                enabled=True,
            )
            session.add(connection)
        else:
            connection.api_key_ciphertext = secrets.seal(
                ApiKeySecret("first-secret")
            ).storage_value()
            connection.enabled = True
        session.add(
            LlmProviderModel(
                id=model_id,
                provider_id=provider_id,
                remote_model_id="stable-model",
                provider_slug=provider.slug,
                adapter_family=provider.adapter_family,
                base_url=provider.default_base_url,
                display_name="Stable model",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                context_limit=None,
                output_limit=None,
                discovery_source="manual",
                available=True,
            )
        )
        await session.commit()

    reference = ModelExtractionConfigReference(
        model_id=model_id,
        chunk_limit=12_000,
        reasoning_effort=None,
    ).to_task_arg()
    resolver = ExtractionConfigResolver(session_factory, settings=get_settings())
    first = await resolver.resolve_task_reference(reference, document_id=uuid4())
    assert first.api_key == "first-secret"
    assert first.model == "stable-model"
    assert first.chunk_limit == 12_000

    async with session_factory() as session:
        connection = await session.get(LlmProviderConnection, provider_id)
        assert connection is not None
        connection.api_key_ciphertext = (
            LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
            .seal(ApiKeySecret("rotated-secret"))
            .storage_value()
        )
        await session.commit()

    second = await resolver.resolve_task_reference(reference, document_id=uuid4())
    assert second.api_key == "rotated-secret"
    assert "secret" not in repr(reference)


async def test_worker_resolves_only_current_secret_for_frozen_emergency_route(
    session_factory,
) -> None:
    reference = EnvironmentExtractionConfigReference(
        execution=EmergencyExtractionExecutionConfig(
            provider_slug="openai",
            remote_model_id="frozen-emergency-model",
            adapter_family="openai",
            base_url="https://frozen.example.test/v1",
            reasoning_effort="high",
        ),
        chunk_limit=8_000,
    ).to_task_arg()
    settings = get_settings().model_copy(
        update={
            "app_extraction_llm_api_key": "current-worker-secret",
            "app_extraction_llm_model": "changed-after-enqueue",
            "app_extraction_llm_provider": "openrouter",
            "app_extraction_llm_base_url": "https://changed.example.test/v1",
            "app_extraction_llm_reasoning_effort": "low",
        }
    )

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=settings,
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.api_key == "current-worker-secret"
    assert resolved.model == "frozen-emergency-model"
    assert resolved.provider == "openai"
    assert resolved.adapter_family == "openai"
    assert resolved.base_url == "https://frozen.example.test/v1"
    assert resolved.reasoning_effort == "high"
    assert resolved.chunk_limit == 8_000
    assert "secret" not in repr(reference)
