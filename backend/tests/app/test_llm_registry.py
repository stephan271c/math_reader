from __future__ import annotations

from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.exceptions import ConflictError
from app.llm_registry.models import LlmCredential, LlmProviderModel
from app.llm_registry.schemas import (
    CredentialCreate,
    ManualModelCreate,
    ManualModelUpdate,
)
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


@pytest.mark.asyncio
async def test_openai_compatible_explicit_refresh_uses_credential_base_url(
    session_factory,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "vision-model",
                        "name": "Vision Model",
                        "capabilities": {"vision": True},
                        "context_window": 128_000,
                        "max_output_tokens": 8_192,
                        "supported_parameters": ["tools"],
                    }
                ]
            },
        )

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        credential = await service.create_credential(
            provider.id,
            CredentialCreate(
                label="local",
                base_url_override="https://models.example.test/v1/",
                secret_json={"api_key": "compatible-secret"},
            ),
        )

        catalog = await service.try_models(provider.id, credential.id)

        assert [request.url for request in requests] == [
            httpx.URL("https://models.example.test/v1/models")
        ]
        assert requests[0].headers["authorization"] == "Bearer compatible-secret"
        assert len(catalog.models) == 1
        model = catalog.models[0]
        assert model.display_name == "Vision Model"
        assert model.capability_hints == {
            "vision": True,
            "supported_parameters": ["tools"],
        }
        assert model.context_limit == 128_000
        assert model.output_limit == 8_192


@pytest.mark.asyncio
async def test_manual_catalog_survives_unavailable_compatible_discovery(
    session_factory,
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="models endpoint is unsupported")

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        credential = await service.create_credential(
            provider.id,
            CredentialCreate(
                label="manual-only",
                base_url_override="https://manual.example.test/v1",
                secret_json={"api_key": "secret"},
            ),
        )
        assert calls == 0
        created = await service.create_manual_model(
            provider.id,
            credential.id,
            ManualModelCreate(
                remote_model_id="private-model", display_name="Private Model"
            ),
        )
        updated = await service.update_manual_model(
            provider.id,
            credential.id,
            created.id,
            ManualModelUpdate(display_name="Friendly Private Model"),
        )
        assert updated.display_name == "Friendly Private Model"
        assert updated.discovery_source == "manual"

        with pytest.raises(Exception, match="discovery is unavailable"):
            await service.try_models(provider.id, credential.id)

        catalog = await service.list_models(provider.id, credential.id)
        assert calls == 1
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("private-model", True)]


@pytest.mark.asyncio
async def test_malformed_multi_item_refresh_retains_complete_previous_catalog(
    session_factory,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "stable", "name": "Stable"}]},
            {
                "data": [
                    {"id": "replacement"},
                    {"id": "invalid", "name": "x" * 513},
                ]
            },
        ]
    )

    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=next(responses))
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
        await service.refresh_models(provider.id, credential.id)

        with pytest.raises(Exception, match="cached catalog was retained"):
            await service.refresh_models(provider.id, credential.id)

        catalog = await service.list_models(provider.id, credential.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_catalog",
    [
        {"data": [{"id": "replacement"}, {"id": "nul\x00model"}]},
        {"data": [{"id": "model"}, {"id": "mo\x00del"}]},
    ],
    ids=["nul-identity", "nul-induced-durable-collision"],
)
async def test_nul_remote_identity_retains_complete_previous_catalog(
    session_factory,
    invalid_catalog,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "stable", "name": "Stable"}]},
            invalid_catalog,
        ]
    )

    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=next(responses))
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
        await service.refresh_models(provider.id, credential.id)

        with pytest.raises(Exception, match="cached catalog was retained"):
            await service.refresh_models(provider.id, credential.id)

        catalog = await service.list_models(provider.id, credential.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]
        stored_ids = await session.scalars(
            select(LlmProviderModel.remote_model_id).where(
                LlmProviderModel.provider_id == provider.id
            )
        )
        assert list(stored_ids) == ["stable"]


class _AsyncpgWrapperError(Exception):
    pass


class _AsyncpgOriginError(Exception):
    def __init__(self, constraint_name: str) -> None:
        super().__init__("originating asyncpg failure")
        self.constraint_name = constraint_name


def _asyncpg_shaped_integrity_error(constraint_name: str) -> IntegrityError:
    origin = _AsyncpgOriginError(constraint_name)
    wrapper = _AsyncpgWrapperError("SQLAlchemy asyncpg wrapper")
    wrapper.__cause__ = origin
    return IntegrityError("statement", {}, wrapper)


class _CommitFailureSession:
    def __init__(self, error: IntegrityError) -> None:
        self.error = error
        self.rolled_back = False
        self.deleted = False

    def add(self, _record: object) -> None:
        pass

    async def delete(self, _record: object) -> None:
        self.deleted = True

    async def commit(self) -> None:
        raise self.error

    async def rollback(self) -> None:
        self.rolled_back = True


@pytest.mark.asyncio
async def test_asyncpg_label_constraint_becomes_typed_credential_conflict(
    monkeypatch,
) -> None:
    session = _CommitFailureSession(
        _asyncpg_shaped_integrity_error("uq_llm_credentials_provider_label")
    )
    service = LlmRegistryService(session)  # type: ignore[arg-type]
    monkeypatch.setattr(service, "_provider", AsyncMock(return_value=object()))

    with pytest.raises(
        ConflictError, match="A credential with this label already exists"
    ):
        await service.create_credential(
            uuid4(),
            CredentialCreate(label="duplicate", secret_json={"api_key": "secret"}),
        )

    assert session.rolled_back is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constraint_name",
    [
        "fk_extraction_pipeline_configs_registry_credential",
        "llm_task_selections_provider_id_credential_id_fkey",
    ],
)
async def test_asyncpg_reference_constraint_becomes_typed_delete_conflict(
    monkeypatch,
    constraint_name,
) -> None:
    session = _CommitFailureSession(_asyncpg_shaped_integrity_error(constraint_name))
    service = LlmRegistryService(session)  # type: ignore[arg-type]
    monkeypatch.setattr(service, "get_credential", AsyncMock(return_value=object()))
    monkeypatch.setattr(
        service, "_credential_is_referenced", AsyncMock(return_value=False)
    )

    with pytest.raises(
        ConflictError, match="cannot be deleted while it is still referenced"
    ):
        await service.delete_credential(uuid4(), uuid4())

    assert session.deleted is True
    assert session.rolled_back is True


@pytest.mark.asyncio
async def test_unknown_asyncpg_constraint_is_not_mislabeled(monkeypatch) -> None:
    expected = _asyncpg_shaped_integrity_error("unrelated_integrity_constraint")
    session = _CommitFailureSession(expected)
    service = LlmRegistryService(session)  # type: ignore[arg-type]
    monkeypatch.setattr(service, "_provider", AsyncMock(return_value=object()))

    with pytest.raises(IntegrityError) as captured:
        await service.create_credential(
            uuid4(),
            CredentialCreate(label="valid", secret_json={"api_key": "secret"}),
        )

    assert captured.value is expected
    assert session.rolled_back is True
