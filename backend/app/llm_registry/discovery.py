"""Provider-specific, secret-safe model discovery adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

from app.llm_registry.contracts import DiscoveredModel, DiscoveryCredential


_MAX_INTEGER_LIMIT = 2_147_483_647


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
        _require_api_key_authentication(credential)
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
        _require_api_key_authentication(credential)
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


def _require_api_key_authentication(credential: DiscoveryCredential) -> None:
    if credential.authentication_kind != "api_key":
        raise ValueError("Credential authentication material is incomplete.")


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
        if (
            not isinstance(display, str)
            or not display.strip()
            or len(display.strip()) > 512
        ):
            raise ValueError("Provider returned an invalid model catalog.")
        models[remote_id] = DiscoveredModel(
            remote_id,
            display.strip(),
            capability_hints=_capability_hints(item),
            context_limit=_integer_limit(
                item, ("context_limit", "context_window", "context_length")
            ),
            output_limit=_output_limit(item),
        )
    return tuple(models[key] for key in sorted(models))


def _capability_hints(item: Mapping[str, Any]) -> dict[str, Any]:
    raw = item.get("capability_hints", item.get("capabilities"))
    if raw is None:
        hints: dict[str, Any] = {}
    elif not isinstance(raw, Mapping) or not all(
        isinstance(key, str) and _is_json_value(value) for key, value in raw.items()
    ):
        raise ValueError("Provider returned an invalid model catalog.")
    else:
        hints = dict(raw)

    supported_parameters = item.get("supported_parameters")
    if supported_parameters is not None:
        if not isinstance(supported_parameters, list) or not all(
            isinstance(value, str) for value in supported_parameters
        ):
            raise ValueError("Provider returned an invalid model catalog.")
        hints["supported_parameters"] = list(supported_parameters)
    return hints


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and _is_json_value(item) for key, item in value.items()
        )
    return False


def _integer_limit(item: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key not in item or item[key] is None:
            continue
        value = item[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value > _MAX_INTEGER_LIMIT
        ):
            raise ValueError("Provider returned an invalid model catalog.")
        return value
    return None


def _output_limit(item: Mapping[str, Any]) -> int | None:
    direct = _integer_limit(
        item, ("output_limit", "max_output_tokens", "max_completion_tokens")
    )
    if direct is not None:
        return direct
    top_provider = item.get("top_provider")
    if top_provider is None:
        return None
    if not isinstance(top_provider, Mapping):
        raise ValueError("Provider returned an invalid model catalog.")
    return _integer_limit(top_provider, ("max_completion_tokens",))
