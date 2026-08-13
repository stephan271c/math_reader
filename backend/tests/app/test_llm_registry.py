from __future__ import annotations

import httpx
import pytest
from sqlalchemy import select

from app.llm_registry.models import LlmCredential
from app.llm_registry.schemas import CredentialCreate
from app.llm_registry.service import LlmRegistryService


@pytest.mark.asyncio
async def test_registry_keeps_credentials_secret_and_catalogs_account_scoped(
    session_factory,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "shared"}, {"id": "only-a"}]},
            {"data": [{"id": "shared"}, {"id": "only-b"}]},
            {"data": [{"id": "shared"}]},
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        first = await service.create_credential(
            provider.id,
            CredentialCreate(label="first", secret_json={"api_key": "secret-a"}),
        )
        second = await service.create_credential(
            provider.id,
            CredentialCreate(label="second", secret_json={"api_key": "secret-b"}),
        )
        assert "secret" not in repr(first).lower()
        assert not hasattr(first, "secret_json")

        first_catalog = await service.refresh_models(provider.id, first.id)
        second_catalog = await service.refresh_models(provider.id, second.id)
        assert {model.remote_model_id for model in first_catalog.models} == {
            "shared",
            "only-a",
        }
        assert {model.remote_model_id for model in second_catalog.models} == {
            "shared",
            "only-b",
        }

        refreshed = await service.refresh_models(provider.id, first.id)
        by_id = {model.remote_model_id: model for model in refreshed.models}
        assert by_id["shared"].available is True
        assert by_id["only-a"].available is False
        second_after = await service.list_models(provider.id, second.id)
        assert (
            next(
                model
                for model in second_after.models
                if model.remote_model_id == "only-b"
            ).available
            is True
        )

    async with session_factory() as session:
        stored = (await session.scalars(select(LlmCredential))).all()
        assert {row.label for row in stored} == {"first", "second"}


@pytest.mark.asyncio
async def test_failed_discovery_retains_cached_catalog(session_factory) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"data": [{"id": "stable"}]})
        return httpx.Response(502, text="upstream included a secret")

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        credential = await service.create_credential(
            provider.id,
            CredentialCreate(label="primary", secret_json={"api_key": "do-not-log"}),
        )
        await service.refresh_models(provider.id, credential.id)
        with pytest.raises(Exception, match="cached catalog was retained") as captured:
            await service.refresh_models(provider.id, credential.id)
        assert "do-not-log" not in repr(captured.value)
        catalog = await service.list_models(provider.id, credential.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]
