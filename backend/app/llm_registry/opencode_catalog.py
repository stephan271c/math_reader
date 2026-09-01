"""Small cached projection of models.dev routing metadata for OpenCode Zen."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast

import httpx

from app.llm_registry.contracts import ApiProtocol, admit_remote_model_id
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    ModelCapabilities,
    build_model_capabilities,
    stable_capability_source_revision,
)
from app.llm_registry.reasoning_capabilities import (
    ModelReasoningControl,
)
from doc_processing.llm_io.reasoning import (
    ReasoningEffort,
    validate_reasoning_effort,
)


MODELS_DEV_CATALOG_URL: Final = "https://models.dev/api.json"
_OPENCODE_PROVIDER_ID: Final = "opencode"
_ADAPTER_PROTOCOLS: Final[Mapping[str, ApiProtocol]] = MappingProxyType(
    {
        "@ai-sdk/openai": "responses",
        "@ai-sdk/openai-compatible": "chat_completions",
    }
)
_MAX_MODELS: Final = 1_000
_MAX_REASONING_OPTIONS: Final = 8
_DEFAULT_EFFORT_ORDER: Final[tuple[ReasoningEffort, ...]] = (
    "medium",
    "high",
    "low",
    "minimal",
    "none",
    "xhigh",
    "max",
)


@dataclass(frozen=True, slots=True)
class OpenCodeCatalogSnapshot:
    revision: str
    capabilities_by_model_id: Mapping[str, ModelCapabilities]
    unsupported_model_ids: frozenset[str]

    @property
    def protocols_by_model_id(self) -> Mapping[str, ApiProtocol]:
        """Compatibility view until discovery consumes the capability projection."""

        return MappingProxyType(
            {
                model_id: capabilities.preferred_protocol
                for model_id, capabilities in self.capabilities_by_model_id.items()
            }
        )


class OpenCodeCatalog:
    """Revalidate one process cache and retain the last valid projection."""

    def __init__(self) -> None:
        self._etag: str | None = None
        self._snapshot: OpenCodeCatalogSnapshot | None = None
        self._refresh_lock = asyncio.Lock()

    @property
    def current_snapshot(self) -> OpenCodeCatalogSnapshot | None:
        return self._snapshot

    async def snapshot(self, *, client: httpx.AsyncClient) -> OpenCodeCatalogSnapshot:
        async with self._refresh_lock:
            return await self._refresh_snapshot(client=client)

    async def _refresh_snapshot(
        self, *, client: httpx.AsyncClient
    ) -> OpenCodeCatalogSnapshot:
        headers = {"Accept": "application/json"}
        conditional_etag = self._etag
        if conditional_etag is not None:
            headers["If-None-Match"] = conditional_etag
        response = await client.get(MODELS_DEV_CATALOG_URL, headers=headers)
        if response.status_code == httpx.codes.NOT_MODIFIED:
            if conditional_etag is None or self._snapshot is None:
                raise ValueError(
                    "models.dev returned 304 without a conditional cached catalog"
                )
            return self._snapshot
        response.raise_for_status()
        snapshot = project_opencode_catalog(response.json())
        self._snapshot = snapshot
        self._etag = _usable_etag_or_none(response.headers.get("etag"))
        return snapshot


_SHARED_OPENCODE_CATALOG = OpenCodeCatalog()


async def opencode_catalog_snapshot(
    *, client: httpx.AsyncClient, revalidate: bool = True
) -> OpenCodeCatalogSnapshot:
    """Return the process-shared, revisioned models.dev capability projection."""

    if not revalidate and _SHARED_OPENCODE_CATALOG.current_snapshot is not None:
        return _SHARED_OPENCODE_CATALOG.current_snapshot
    return await _SHARED_OPENCODE_CATALOG.snapshot(client=client)


def _usable_etag_or_none(raw_etag: str | None) -> str | None:
    if raw_etag is None:
        return None
    etag = raw_etag.strip()
    opaque_tag = etag[2:] if etag.startswith("W/") else etag
    if (
        len(opaque_tag) < 2
        or not opaque_tag.startswith('"')
        or not opaque_tag.endswith('"')
        or '"' in opaque_tag[1:-1]
    ):
        return None
    return etag


def project_opencode_catalog(payload: object) -> OpenCodeCatalogSnapshot:
    """Project exact OpenCode adapter and reasoning capability metadata."""

    if not isinstance(payload, Mapping):
        raise ValueError("models.dev returned an invalid provider catalog")
    provider = payload.get(_OPENCODE_PROVIDER_ID)
    if not isinstance(provider, Mapping):
        raise ValueError("models.dev omitted the OpenCode provider catalog")
    provider_id = provider.get("id")
    default_adapter = provider.get("npm")
    raw_models = provider.get("models")
    if (
        provider_id != _OPENCODE_PROVIDER_ID
        or not isinstance(default_adapter, str)
        or not isinstance(raw_models, Mapping)
        or len(raw_models) > _MAX_MODELS
    ):
        raise ValueError("models.dev returned an invalid OpenCode provider catalog")

    projected: dict[str, tuple[ApiProtocol, ModelReasoningControl | None]] = {}
    unsupported: set[str] = set()
    for raw_key, raw_model in raw_models.items():
        try:
            model_id = admit_remote_model_id(raw_key)
        except ValueError:
            raise ValueError(
                "models.dev returned an invalid OpenCode model ID"
            ) from None
        if not isinstance(raw_model, Mapping) or raw_model.get("id") != model_id:
            raise ValueError("models.dev returned mismatched OpenCode model identities")
        adapter = _model_adapter(raw_model, default_adapter=default_adapter)
        if adapter is None:
            continue
        protocol = _ADAPTER_PROTOCOLS.get(adapter)
        if protocol is None:
            unsupported.add(model_id)
        else:
            projected[model_id] = (protocol, _reasoning_control(raw_model))

    revision = stable_capability_source_revision(
        "models-dev-v1",
        {
            "models": {
                model_id: {
                    "preferred_protocol": protocol,
                    "reasoning_control": _reasoning_control_projection(control),
                }
                for model_id, (protocol, control) in sorted(projected.items())
            },
            "unsupported_model_ids": sorted(unsupported),
        },
    )
    source = CapabilitySourceRef(kind="models_dev", revision=revision)
    capabilities = {
        model_id: build_model_capabilities(
            supported_protocols=(protocol,),
            preferred_protocol=protocol,
            reasoning_control=reasoning_control,
            sources=(source,),
        )
        for model_id, (protocol, reasoning_control) in projected.items()
    }
    return OpenCodeCatalogSnapshot(
        revision=revision,
        capabilities_by_model_id=MappingProxyType(capabilities),
        unsupported_model_ids=frozenset(unsupported),
    )


def _model_adapter(
    raw_model: Mapping[object, object], *, default_adapter: str
) -> str | None:
    provider_override = raw_model.get("provider")
    if provider_override is None:
        return default_adapter
    if not isinstance(provider_override, Mapping):
        return None
    adapter = provider_override.get("npm")
    return adapter if isinstance(adapter, str) and adapter else None


def _reasoning_control(
    raw_model: Mapping[object, object],
) -> ModelReasoningControl | None:
    if raw_model.get("reasoning") is not True:
        return None
    raw_options = raw_model.get("reasoning_options")
    if not isinstance(raw_options, list) or len(raw_options) > _MAX_REASONING_OPTIONS:
        return None

    effort_options: tuple[ReasoningEffort, ...] | None = None
    has_toggle = False
    for raw_option in raw_options:
        if not isinstance(raw_option, Mapping):
            return None
        option_type = raw_option.get("type")
        if option_type == "toggle":
            if has_toggle:
                return None
            has_toggle = True
            continue
        if option_type != "effort":
            continue
        if effort_options is not None:
            return None
        raw_values = raw_option.get("values")
        if (
            not isinstance(raw_values, list)
            or not raw_values
            or len(raw_values) > _MAX_REASONING_OPTIONS
        ):
            return None
        try:
            admitted_values = tuple(
                validate_reasoning_effort(value) for value in raw_values
            )
        except ValueError:
            return None
        if any(value in {None, "default"} for value in admitted_values) or len(
            set(admitted_values)
        ) != len(admitted_values):
            return None
        effort_options = cast(tuple[ReasoningEffort, ...], admitted_values)

    if effort_options is None:
        return (
            ModelReasoningControl(
                kind="toggle",
                options=("none", "default"),
                default="default",
            )
            if has_toggle
            else None
        )
    if has_toggle:
        return None
    default = cast(
        ReasoningEffort,
        next(effort for effort in _DEFAULT_EFFORT_ORDER if effort in effort_options),
    )
    return ModelReasoningControl(
        kind="effort",
        options=effort_options,
        default=default,
    )


def _reasoning_control_projection(
    control: ModelReasoningControl | None,
) -> object:
    if control is None:
        return None
    return {
        "kind": control.kind,
        "options": list(control.options),
        "default": control.default,
    }


__all__ = [
    "MODELS_DEV_CATALOG_URL",
    "OpenCodeCatalog",
    "OpenCodeCatalogSnapshot",
    "opencode_catalog_snapshot",
    "project_opencode_catalog",
]
