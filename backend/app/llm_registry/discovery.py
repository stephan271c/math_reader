"""Provider-specific, secret-safe model discovery adapters."""

from __future__ import annotations

from collections.abc import Mapping
import httpx

from app.llm_registry.contracts import (
    DiscoveredModel,
    DiscoveryCredential,
    ProviderReasoningHints,
    admit_remote_model_id,
)
from app.llm_registry.provider_catalog import provider_descriptors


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
        api_key = credential.api_key.get_secret_value()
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
        api_key = credential.api_key.get_secret_value()
        response = await client.get(
            f"{credential.base_url.rstrip('/')}/models",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        )
        response.raise_for_status()
        return _normalize_models_payload(response.json())


def adapters() -> dict[str, object]:
    openai = OpenAICompatibleDiscoveryAdapter()
    return {
        descriptor.slug: (
            AnthropicDiscoveryAdapter()
            if descriptor.adapter_family == "anthropic"
            else openai
        )
        for descriptor in provider_descriptors()
        if descriptor.supports_live_discovery
    }


def _normalize_models_payload(payload: object) -> tuple[DiscoveredModel, ...]:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
        raise ValueError("Provider returned an invalid model catalog.")
    models: dict[str, DiscoveredModel] = {}
    for item in payload["data"]:
        if not isinstance(item, Mapping):
            raise ValueError("Provider returned an invalid model catalog.")
        try:
            remote_id = admit_remote_model_id(item.get("id"))
        except ValueError:
            raise ValueError("Provider returned an invalid model catalog.")
        if remote_id in models:
            raise ValueError("Provider returned duplicate model identities.")
        display = _display_name(item, remote_id)
        models[remote_id] = DiscoveredModel(
            remote_id,
            display,
            provider_reasoning_hints=_provider_reasoning_hints(item),
        )
    return tuple(models[key] for key in sorted(models))


def _display_name(item: Mapping[str, object], remote_id: str) -> str:
    for key in ("display_name", "name"):
        value = item.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 512:
            raise ValueError("Provider returned an invalid model catalog.")
        return value.strip()
    return remote_id


def _provider_reasoning_hints(
    item: Mapping[str, object],
) -> ProviderReasoningHints:
    """Project untrusted discovery metadata to reasoning-only admission inputs."""

    raw = item.get("capability_hints", item.get("capabilities"))
    if raw is None:
        hints: ProviderReasoningHints = {}
    elif not isinstance(raw, Mapping):
        raise ValueError("Provider returned an invalid model catalog.")
    else:
        hints = {}
        if "reasoning_control" in raw:
            hints["reasoning_control"] = raw["reasoning_control"]

    supported_parameters = item.get("supported_parameters")
    if supported_parameters is not None:
        if not isinstance(supported_parameters, list) or not all(
            isinstance(value, str) for value in supported_parameters
        ):
            raise ValueError("Provider returned an invalid model catalog.")
        hints["supported_parameters"] = list(supported_parameters)
    return hints
