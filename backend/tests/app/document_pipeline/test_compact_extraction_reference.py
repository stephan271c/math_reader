from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select

from app.core.config import get_settings
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigResolver,
    ModelExtractionConfigReference,
)
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
)


async def test_worker_resolves_current_secret_from_compact_model_identity(
    session_factory,
) -> None:
    model_id = uuid4()
    async with session_factory() as session:
        provider = await session.scalar(
            select(LlmProvider).where(LlmProvider.slug == "openai")
        )
        assert provider is not None
        provider_id = provider.id
        connection = await session.get(LlmProviderConnection, provider_id)
        if connection is None:
            connection = LlmProviderConnection(
                provider_id=provider_id,
                base_url_override=None,
                authentication_kind="api_key",
                secret_json={"api_key": "first-secret"},
                enabled=True,
            )
            session.add(connection)
        else:
            connection.authentication_kind = "api_key"
            connection.secret_json = {"api_key": "first-secret"}
            connection.enabled = True
        session.add(
            LlmProviderModel(
                id=model_id,
                provider_id=provider_id,
                remote_model_id="stable-model",
                display_name="Stable model",
                capability_hints={},
                context_limit=None,
                output_limit=None,
                discovery_source="manual",
                discovered_at=None,
                available=True,
                last_seen_at=datetime.now(UTC),
                enabled=True,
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
        connection.secret_json = {"api_key": "rotated-secret"}
        await session.commit()

    second = await resolver.resolve_task_reference(reference, document_id=uuid4())
    assert second.api_key == "rotated-secret"
    assert "secret" not in repr(reference)
