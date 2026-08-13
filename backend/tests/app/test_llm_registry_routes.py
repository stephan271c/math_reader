from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import select

from app.llm_registry.models import (
    LlmCredential,
    LlmCredentialModelAvailability,
    LlmProviderModel,
)


@pytest.mark.asyncio
async def test_registry_routes_never_return_credential_secrets(client) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    openai = next(provider for provider in providers if provider["slug"] == "openai")
    response = await client.post(
        f"/api/v1/llm/providers/{openai['id']}/credentials",
        json={
            "label": "local",
            "authentication_kind": "api_key",
            "secret_json": {"api_key": "super-secret"},
        },
    )
    assert response.status_code == 201
    credential = response.json()
    assert credential["configured"] is True
    assert "secret" not in str(credential).lower()

    status = await client.get(
        f"/api/v1/llm/providers/{openai['id']}/credentials/{credential['id']}"
    )
    assert status.status_code == 200
    assert "super-secret" not in status.text
    assert "secret_json" not in status.text

    renamed = await client.patch(
        f"/api/v1/llm/providers/{openai['id']}/credentials/{credential['id']}",
        json={"label": "renamed", "enabled": False},
    )
    assert renamed.status_code == 200
    assert renamed.json()["label"] == "renamed"
    assert renamed.json()["enabled"] is False

    deleted = await client.delete(
        f"/api/v1/llm/providers/{openai['id']}/credentials/{credential['id']}"
    )
    assert deleted.status_code == 204


def test_registry_openapi_marks_secret_write_only(openapi_schema: dict) -> None:
    schemas = openapi_schema["components"]["schemas"]
    writable = schemas["CredentialCreate"]
    assert writable["properties"]["secret_json"]["writeOnly"] is True
    for name, schema in schemas.items():
        if name == "CredentialCreate":
            continue
        assert "secret_json" not in schema.get("properties", {}), name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authentication_kind,secret_json",
    [
        ("oauth", {"api_key": "credential-secret"}),
        ("api_key", {}),
        ("api_key", {"api_key": "   "}),
        ("api_key", {"api_key": {"nested": "credential-secret"}}),
        ("api_key", {"api_key": 12345}),
        ("api_key", {"api_key": "credential-secret", "extra": "credential-secret"}),
    ],
)
async def test_credential_validation_rejects_unsupported_secret_shapes_without_echo(
    client,
    authentication_kind,
    secret_json,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai")

    response = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials",
        json={
            "label": "invalid",
            "authentication_kind": authentication_kind,
            "secret_json": secret_json,
        },
    )

    assert response.status_code == 422
    assert "credential-secret" not in response.text
    assert "12345" not in response.text
    assert '"input"' not in response.text


@pytest.mark.asyncio
async def test_blank_and_duplicate_credential_rename_are_stable_conflicts(
    client,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai")

    async def create(label: str) -> dict:
        response = await client.post(
            f"/api/v1/llm/providers/{provider['id']}/credentials",
            json={"label": label, "secret_json": {"api_key": "secret"}},
        )
        assert response.status_code == 201
        return response.json()

    first = await create("first")
    await create("second")
    duplicate_create = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials",
        json={"label": " second ", "secret_json": {"api_key": "secret"}},
    )
    blank = await client.patch(
        f"/api/v1/llm/providers/{provider['id']}/credentials/{first['id']}",
        json={"label": "   "},
    )
    duplicate = await client.patch(
        f"/api/v1/llm/providers/{provider['id']}/credentials/{first['id']}",
        json={"label": " second "},
    )

    assert blank.status_code == 422
    assert duplicate_create.status_code == 409
    assert duplicate_create.json()["error"]["code"] == "conflict"
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "conflict"


@pytest.mark.asyncio
async def test_status_only_reports_supported_stored_credentials_as_configured(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai")
    async with session_factory() as session:
        malformed = LlmCredential(
            provider_id=UUID(provider["id"]),
            label="legacy-malformed",
            base_url_override=None,
            authentication_kind="oauth",
            secret_json={"token": "must-not-leak"},
            enabled=True,
        )
        session.add(malformed)
        await session.commit()
        malformed_id = malformed.id

    response = await client.get(
        f"/api/v1/llm/providers/{provider['id']}/credentials/{malformed_id}"
    )

    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert "must-not-leak" not in response.text


@pytest.mark.asyncio
async def test_manual_model_create_and_update_routes(client) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")
    credential_response = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials",
        json={
            "label": "manual",
            "base_url_override": "https://manual.example.test/v1",
            "secret_json": {"api_key": "secret"},
        },
    )
    credential = credential_response.json()
    created = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials/{credential['id']}/models",
        json={"remote_model_id": "private/model"},
    )
    assert created.status_code == 201
    assert created.json()["display_name"] == "private/model"

    updated = await client.patch(
        f"/api/v1/llm/providers/{provider['id']}/credentials/"
        f"{credential['id']}/models/{created.json()['id']}",
        json={"display_name": "Private Model"},
    )
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Private Model"


@pytest.mark.asyncio
async def test_manual_model_rejects_nul_identity_without_persisting_rows(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")
    credential_response = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials",
        json={
            "label": "manual-nul",
            "base_url_override": "https://manual.example.test/v1",
            "secret_json": {"api_key": "secret"},
        },
    )
    credential = credential_response.json()

    rejected = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/credentials/{credential['id']}/models",
        json={"remote_model_id": "mo\x00del"},
    )

    assert rejected.status_code == 422
    async with session_factory() as session:
        provider_models = await session.scalars(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == UUID(provider["id"])
            )
        )
        availability = await session.scalars(
            select(LlmCredentialModelAvailability).where(
                LlmCredentialModelAvailability.credential_id == UUID(credential["id"])
            )
        )
        assert list(provider_models) == []
        assert list(availability) == []
