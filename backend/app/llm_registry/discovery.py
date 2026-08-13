"""Provider-specific, secret-safe model discovery adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from app.llm_registry.contracts import DiscoveredModel, DiscoveryCredential


class UnsupportedDiscoveryError(RuntimeError):
    pass


class ManualCatalogAdapter:
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        del credential, client
        raise UnsupportedDiscoveryError("This provider uses a curated manual catalog.")


class OpenAICompatibleDiscoveryAdapter:
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        api_key = _required_secret(credential.secret_json, "api_key")
        response = await client.get(
            f"{credential.base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response.raise_for_status()
        return _normalize_models_payload(response.json())


class AnthropicDiscoveryAdapter:
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        api_key = _required_secret(credential.secret_json, "api_key")
        response = await client.get(
            f"{credential.base_url.rstrip('/')}/models",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        )
        response.raise_for_status()
        return _normalize_models_payload(response.json())


def adapters() -> dict[str, object]:
    openai = OpenAICompatibleDiscoveryAdapter()
    return {
        "zai": openai,
        "openai": openai,
        "openai-compatible": openai,
        "openrouter": openai,
        "anthropic": AnthropicDiscoveryAdapter(),
    }


def _required_secret(secret_json: Mapping[str, Any], key: str) -> str:
    value = secret_json.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Credential authentication material is incomplete.")
    return value


def _normalize_models_payload(payload: object) -> tuple[DiscoveredModel, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
        raise ValueError("Provider returned an invalid model catalog.")
    models: dict[str, DiscoveredModel] = {}
    for item in payload["data"]:
        if not isinstance(item, Mapping):
            raise ValueError("Provider returned an invalid model catalog.")
        remote_id = item.get("id")
        if (
            not isinstance(remote_id, str)
            or not remote_id.strip()
            or len(remote_id) > 512
        ):
            raise ValueError("Provider returned an invalid model catalog.")
        remote_id = remote_id.strip()
        if remote_id in models:
            raise ValueError("Provider returned duplicate model identities.")
        display = item.get("display_name") or item.get("name") or remote_id
        if not isinstance(display, str) or not display.strip():
            raise ValueError("Provider returned an invalid model catalog.")
        models[remote_id] = DiscoveredModel(remote_id, display.strip())
    return tuple(models[key] for key in sorted(models))
