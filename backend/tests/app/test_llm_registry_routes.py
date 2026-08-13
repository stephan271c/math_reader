from __future__ import annotations

import pytest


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
