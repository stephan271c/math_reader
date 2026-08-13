from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings
from app.llm_registry.schemas import (
    CredentialCreate,
    CredentialUpdate,
    TaskSelectionUpdate,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


@pytest.mark.asyncio
async def test_task_selections_validate_complete_available_routes(
    session_factory,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"data": [{"id": "chat-model", "name": "Chat Model"}]}
                )
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        credential = await service.create_credential(
            provider.id,
            CredentialCreate(label="primary", secret_json={"api_key": "secret"}),
        )
        catalog = await service.refresh_models(provider.id, credential.id)
        model = catalog.models[0]
        selected = await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerId=provider.id,
                credentialId=credential.id,
                modelId=model.id,
                reasoningEffort="high",
            ),
            settings=Settings(_env_file=None),
        )
        assert selected.available is True
        assert selected.route is not None
        assert selected.reasoning_effort == "high"

        resolved = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT, settings=Settings(_env_file=None)
        )
        assert resolved.remote_model_id == "chat-model"
        assert resolved.api_key == "secret"
        assert "secret" not in repr(resolved)

        with pytest.raises(Exception, match="still referenced"):
            await service.delete_credential(provider.id, credential.id)

        await service.update_credential(
            provider.id,
            credential.id,
            CredentialUpdate(enabled=False),
        )
        with pytest.raises(Exception, match="disabled or unavailable"):
            await service.resolve_route(
                LlmTaskKind.AGENT_CHAT, settings=Settings(_env_file=None)
            )


@pytest.mark.asyncio
async def test_task_selection_api_exposes_reserved_subagent_kind(client) -> None:
    response = await client.get("/api/v1/llm/task-selections")
    assert response.status_code == 200
    assert {row["taskKind"] for row in response.json()} == {
        "agent_chat",
        "statement_extraction",
        "subagent_default",
    }
