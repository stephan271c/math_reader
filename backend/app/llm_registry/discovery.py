"""Provider-specific, secret-safe model discovery adapters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
import httpx

from app.llm_registry.contracts import (
    DiscoveredModel,
    DiscoveryCredential,
    ModelDiscoveryAdapter,
    ProviderReasoningHints,
    admit_api_protocol,
    admit_remote_model_id,
    normalize_invocation_base_url,
)
from app.llm_registry.provider_catalog import ProviderDescriptor, provider_descriptors
from app.llm_registry.opencode_catalog import (
    OpenCodeCatalog,
    opencode_catalog_snapshot,
)


class UnsupportedDiscoveryError(RuntimeError):
    pass


class OpenAICompatibleDiscoveryAdapter:
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        api_key = credential.api_key.get_secret_value()
        base_url = normalize_invocation_base_url(credential.base_url)
        if base_url is None:
            raise ValueError("Discovery requires a base URL.")
        response = await client.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response.raise_for_status()
        return _normalize_models_payload(response.json())


class AnthropicDiscoveryAdapter:
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        api_key = credential.api_key.get_secret_value()
        base_url = normalize_invocation_base_url(credential.base_url)
        if base_url is None:
            raise ValueError("Discovery requires a base URL.")
        url = f"{base_url}/models"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        models: dict[str, DiscoveredModel] = {}
        after_id: str | None = None
        while True:
            response = await client.get(
                url,
                headers=headers,
                params=None if after_id is None else {"after_id": after_id},
            )
            response.raise_for_status()
            payload = response.json()
            page = _normalize_models_payload(payload)
            for model in page:
                if model.remote_model_id in models:
                    raise ValueError("Provider returned duplicate model identities.")
                models[model.remote_model_id] = model
            if len(models) > 1_000:
                raise ValueError("Provider returned too many model identities.")
            if not isinstance(payload, Mapping):
                raise ValueError("Provider returned an invalid model catalog.")
            has_more = payload.get("has_more")
            if not isinstance(has_more, bool):
                raise ValueError("Provider returned an invalid model catalog.")
            if not has_more:
                return tuple(models[key] for key in sorted(models))
            try:
                next_after_id = admit_remote_model_id(payload.get("last_id"))
            except ValueError:
                raise ValueError(
                    "Provider returned incomplete model pagination."
                ) from None
            raw_page = payload["data"]
            try:
                raw_last_item = raw_page[-1]
                if not isinstance(raw_last_item, Mapping):
                    raise ValueError
                actual_last_id = admit_remote_model_id(raw_last_item.get("id"))
            except (IndexError, ValueError):
                raise ValueError(
                    "Provider returned incomplete model pagination."
                ) from None
            if next_after_id == after_id or next_after_id != actual_last_id:
                raise ValueError("Provider returned incomplete model pagination.")
            after_id = next_after_id


class OpenCodeDiscoveryAdapter:
    def __init__(self, *, catalog: OpenCodeCatalog | None = None) -> None:
        self._catalog = catalog

    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]:
        live_models = await _OPENAI_COMPATIBLE_ADAPTER.discover(
            credential, client=client
        )
        try:
            catalog = (
                await opencode_catalog_snapshot(client=client)
                if self._catalog is None
                else await self._catalog.snapshot(client=client)
            )
        except (httpx.HTTPError, ValueError):
            catalog = None
        discovered: list[DiscoveredModel] = []
        for model in live_models:
            explicitly_unsupported = (
                catalog is not None
                and model.remote_model_id in catalog.unsupported_model_ids
            )
            discovered.append(
                DiscoveredModel(
                    remote_model_id=model.remote_model_id,
                    display_name=model.display_name,
                    published_api_protocol=(
                        None if explicitly_unsupported else model.published_api_protocol
                    ),
                    published_capabilities=(
                        None
                        if catalog is None or explicitly_unsupported
                        else catalog.capabilities_by_model_id.get(model.remote_model_id)
                    ),
                    published_capabilities_unsupported=explicitly_unsupported,
                    provider_reasoning_hints=(
                        {} if explicitly_unsupported else model.provider_reasoning_hints
                    ),
                )
            )
        return tuple(discovered)


def build_discovery_adapter_registry(
    descriptors: Iterable[ProviderDescriptor],
    adapters_by_family: Mapping[str, ModelDiscoveryAdapter],
) -> Mapping[str, ModelDiscoveryAdapter]:
    """Bind live-discovery descriptors to adapters at process construction."""

    registry: dict[str, ModelDiscoveryAdapter] = {}
    missing: list[str] = []
    for descriptor in descriptors:
        if not descriptor.supports_live_discovery:
            continue
        adapter = adapters_by_family.get(descriptor.adapter_family)
        if adapter is None:
            missing.append(f"{descriptor.slug} ({descriptor.adapter_family})")
            continue
        registry[descriptor.slug] = adapter
    if missing:
        raise RuntimeError(
            "Live-discovery provider descriptors lack registered adapters: "
            + ", ".join(sorted(missing))
        )
    return MappingProxyType(registry)


_OPENAI_COMPATIBLE_ADAPTER = OpenAICompatibleDiscoveryAdapter()
DISCOVERY_ADAPTERS = build_discovery_adapter_registry(
    provider_descriptors(),
    {
        "zai": _OPENAI_COMPATIBLE_ADAPTER,
        "openai": _OPENAI_COMPATIBLE_ADAPTER,
        "openai_compatible": _OPENAI_COMPATIBLE_ADAPTER,
        "openrouter": _OPENAI_COMPATIBLE_ADAPTER,
        "anthropic": AnthropicDiscoveryAdapter(),
    },
)
DISCOVERY_ADAPTERS = MappingProxyType(
    {**DISCOVERY_ADAPTERS, "opencode": OpenCodeDiscoveryAdapter()}
)


def discovery_adapter(provider_slug: str) -> ModelDiscoveryAdapter:
    """Return the statically registered adapter for one live provider."""

    try:
        return DISCOVERY_ADAPTERS[provider_slug]
    except KeyError:
        raise UnsupportedDiscoveryError(
            "This provider does not support model discovery."
        ) from None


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
            published_api_protocol=_published_api_protocol(item),
        )
    return tuple(models[key] for key in sorted(models))


def _display_name(item: Mapping[str, object], remote_id: str) -> str:
    for key in ("display_name", "name"):
        value = item.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip() and len(value.strip()) <= 512:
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
        hints = {}
    else:
        hints = {}
        if "reasoning_control" in raw:
            hints["reasoning_control"] = raw["reasoning_control"]

    supported_parameters = item.get("supported_parameters")
    if supported_parameters is not None:
        if isinstance(supported_parameters, list) and all(
            isinstance(value, str) for value in supported_parameters
        ):
            hints["supported_parameters"] = list(supported_parameters)
    return hints


def _published_api_protocol(item: Mapping[str, object]):
    """Project only an exact optional remote protocol fact."""

    value = item.get("api_protocol")
    if value is None:
        return None
    try:
        return admit_api_protocol(value)
    except ValueError:
        return None
