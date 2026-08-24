from __future__ import annotations

import httpx
import pytest
from sqlalchemy import inspect

from app.core.exceptions import ConflictError, ServiceUnavailableError
from app.llm_registry.models import LlmProviderModel
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
)
from app.llm_registry.service import LlmRegistryService


class _SequencedTransport(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        response.request = request
        return response


@pytest.mark.asyncio
async def test_remote_refresh_atomically_replaces_mutable_cache_after_validation(
    session_factory,
) -> None:
    transport = _SequencedTransport(
        [
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "First"},
                        {"id": "removed", "name": "Removed"},
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "Changed"},
                        {"id": "first", "name": "Duplicate"},
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "Changed"},
                        {"id": "new", "name": "New"},
                    ]
                },
            ),
        ]
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))
        first = await service.refresh_models("openai")
        assert {row.remote_model_id for row in first.models} == {"first", "removed"}

        with pytest.raises(
            ServiceUnavailableError, match="cached catalog was retained"
        ):
            await service.refresh_models("openai")
        retained = await service.list_models("openai")
        assert {(row.remote_model_id, row.display_name) for row in retained.models} == {
            ("first", "First"),
            ("removed", "Removed"),
        }

        replaced = await service.refresh_models("openai")
        assert {(row.remote_model_id, row.display_name) for row in replaced.models} == {
            ("first", "Changed"),
            ("new", "New"),
        }


@pytest.mark.asyncio
async def test_connection_mutation_invalidates_only_remote_cache(
    session_factory,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"data": [{"id": "remote-model"}]}
                )
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))
        await service.refresh_models("openai")
        assert [
            row.remote_model_id for row in (await service.list_models("openai")).models
        ] == ["remote-model"]

        await service.update_connection("openai", ConnectionUpdate(enabled=False))
        assert (await service.list_models("openai")).models == []

        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="manual-secret",
                base_url_override="https://manual.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual/model"),
        )
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://changed.example/v1"),
        )
        manual = await service.list_models("openai-compatible")

    assert [(row.remote_model_id, row.editable) for row in manual.models] == [
        ("manual/model", True)
    ]


@pytest.mark.asyncio
async def test_failed_discovery_retains_manual_and_remote_entries(
    session_factory,
) -> None:
    transport = _SequencedTransport(
        [
            httpx.Response(200, json={"data": [{"id": "remote-model"}]}),
            httpx.Response(503, json={"error": "unavailable"}),
        ]
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual-model"),
        )
        first = await service.try_models("openai-compatible")
        assert {row.remote_model_id for row in first.models} == {
            "manual-model",
            "remote-model",
        }

        with pytest.raises(ServiceUnavailableError):
            await service.try_models("openai-compatible")
        retained = await service.list_models("openai-compatible")

    assert {row.remote_model_id for row in retained.models} == {
        "manual-model",
        "remote-model",
    }


@pytest.mark.asyncio
async def test_manual_model_is_current_symbolic_entry_and_usable_without_discovery(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        created = await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(
                remote_model_id="private/model",
                display_name="Private",
            ),
        )
        with pytest.raises(ConflictError, match="already exists"):
            await service.create_manual_model(
                "openai-compatible",
                ManualModelCreate(remote_model_id="private/model"),
            )

        row = await session.get(
            LlmProviderModel,
            ("openai-compatible", "private/model"),
        )

    assert created.remote_model_id == "private/model"
    assert created.editable is True
    assert row is not None
    assert row.discovery_source == "manual"


def test_registry_orm_has_no_uuid_fingerprint_or_authority_residue() -> None:
    columns = {column.key for column in inspect(LlmProviderModel).columns}
    assert columns == {
        "provider_slug",
        "remote_model_id",
        "display_name",
        "capability_hints",
        "context_limit",
        "output_limit",
        "discovery_source",
        "available",
    }
    assert tuple(column.key for column in inspect(LlmProviderModel).primary_key) == (
        "provider_slug",
        "remote_model_id",
    )
