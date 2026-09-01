"""Application-owned descriptors for providers admitted to model settings."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping
from urllib.parse import urlsplit

from app.llm_registry.contracts import (
    AdapterFamily,
    ApiProtocol,
    admit_remote_model_id,
    normalize_invocation_base_url,
)


CredentialFieldKind = Literal["api_key", "base_url"]
CatalogStrategy = Literal["litellm", "external", "manual"]


@dataclass(frozen=True, slots=True)
class ProviderCredentialField:
    """One deliberately supported field in a provider connection form."""

    kind: CredentialFieldKind
    label: str
    secret: bool
    required: bool = True


@dataclass(frozen=True, slots=True)
class EndpointModelPriority:
    """Presentation-only model priorities for one recognizable endpoint."""

    path: str
    model_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        normalized_path = self.path.rstrip("/")
        if not normalized_path.startswith("/") or normalized_path == "/":
            raise ValueError("Model-priority endpoint path is invalid.")
        if len(set(self.model_ids)) != len(self.model_ids):
            raise ValueError("Model-priority IDs must be unique.")
        for model_id in self.model_ids:
            admit_remote_model_id(model_id)
        object.__setattr__(self, "path", normalized_path)


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Stable application configuration for one admitted provider."""

    slug: str
    litellm_provider: str | None
    display_name: str
    default_base_url: str | None
    credential_fields: tuple[ProviderCredentialField, ...]
    catalog_strategy: CatalogStrategy
    supports_live_discovery: bool
    supports_manual_models: bool
    adapter_family: AdapterFamily
    featured_order: int
    api_protocol_policy: ApiProtocol | None = None
    endpoint_model_priorities: tuple[EndpointModelPriority, ...] = ()

    def __post_init__(self) -> None:
        if self.catalog_strategy == "litellm" and (
            self.litellm_provider is None or not self.litellm_provider.strip()
        ):
            raise ValueError(
                "LiteLLM catalog providers require a nonblank LiteLLM provider mapping."
            )
        priority_paths = tuple(
            priority.path for priority in self.endpoint_model_priorities
        )
        if len(set(priority_paths)) != len(priority_paths):
            raise ValueError("Model-priority endpoint paths must be unique.")


API_KEY_FIELD = ProviderCredentialField(
    kind="api_key",
    label="API key",
    secret=True,
)
BASE_URL_FIELD = ProviderCredentialField(
    kind="base_url",
    label="Base API URL",
    secret=False,
)


_PROVIDER_DESCRIPTORS = (
    ProviderDescriptor(
        slug="zai",
        litellm_provider="zai",
        display_name="Z.ai",
        default_base_url="https://api.z.ai/api/paas/v4",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="zai",
        featured_order=0,
        endpoint_model_priorities=(
            EndpointModelPriority(
                path="/api/coding/paas/v4",
                model_ids=("glm-5-turbo", "glm-5.3", "glm-5.3-flash"),
            ),
        ),
    ),
    ProviderDescriptor(
        slug="openai",
        litellm_provider="openai",
        display_name="OpenAI",
        default_base_url="https://api.openai.com/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai",
        featured_order=1,
    ),
    ProviderDescriptor(
        slug="openai-compatible",
        litellm_provider=None,
        display_name="OpenAI-compatible",
        default_base_url=None,
        credential_fields=(BASE_URL_FIELD, API_KEY_FIELD),
        catalog_strategy="manual",
        supports_live_discovery=True,
        supports_manual_models=True,
        adapter_family="openai_compatible",
        featured_order=2,
    ),
    ProviderDescriptor(
        slug="openrouter",
        litellm_provider="openrouter",
        display_name="OpenRouter",
        default_base_url="https://openrouter.ai/api/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openrouter",
        featured_order=3,
        api_protocol_policy="chat_completions",
    ),
    ProviderDescriptor(
        slug="opencode",
        litellm_provider=None,
        display_name="OpenCode Zen",
        default_base_url=None,
        credential_fields=(BASE_URL_FIELD, API_KEY_FIELD),
        catalog_strategy="external",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=4,
    ),
    ProviderDescriptor(
        slug="anthropic",
        litellm_provider="anthropic",
        display_name="Anthropic",
        default_base_url="https://api.anthropic.com/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="anthropic",
        featured_order=5,
    ),
    ProviderDescriptor(
        slug="deepseek",
        litellm_provider="deepseek",
        display_name="DeepSeek",
        default_base_url="https://api.deepseek.com",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=6,
    ),
    ProviderDescriptor(
        slug="xai",
        litellm_provider="xai",
        display_name="xAI",
        default_base_url="https://api.x.ai/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=7,
    ),
    ProviderDescriptor(
        slug="groq",
        litellm_provider="groq",
        display_name="Groq",
        default_base_url="https://api.groq.com/openai/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=8,
    ),
    ProviderDescriptor(
        slug="mistral",
        litellm_provider="mistral",
        display_name="Mistral AI",
        default_base_url="https://api.mistral.ai/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=9,
    ),
    ProviderDescriptor(
        slug="together_ai",
        litellm_provider="together_ai",
        display_name="Together AI",
        default_base_url="https://api.together.xyz/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=10,
    ),
    ProviderDescriptor(
        slug="cerebras",
        litellm_provider="cerebras",
        display_name="Cerebras",
        default_base_url="https://api.cerebras.ai/v1",
        credential_fields=(API_KEY_FIELD,),
        catalog_strategy="litellm",
        supports_live_discovery=True,
        supports_manual_models=False,
        adapter_family="openai_compatible",
        featured_order=11,
    ),
)


def _build_registry() -> Mapping[str, ProviderDescriptor]:
    ordered = tuple(sorted(_PROVIDER_DESCRIPTORS, key=lambda item: item.featured_order))
    by_slug = {descriptor.slug: descriptor for descriptor in ordered}
    if len(by_slug) != len(ordered):
        raise RuntimeError("Provider descriptor slugs must be unique.")
    return MappingProxyType(by_slug)


PROVIDER_DESCRIPTORS: Mapping[str, ProviderDescriptor] = _build_registry()


def provider_descriptors() -> tuple[ProviderDescriptor, ...]:
    """Return admitted providers in their presentation order."""

    return tuple(PROVIDER_DESCRIPTORS.values())


def provider_descriptor(provider_slug: str) -> ProviderDescriptor:
    """Return one admitted descriptor or raise for an unknown provider."""

    try:
        return PROVIDER_DESCRIPTORS[provider_slug]
    except KeyError:
        raise ValueError(f"Unknown LLM provider: {provider_slug}") from None


def durable_effective_base_url(
    provider_slug: str,
    stored_override: str | None,
) -> str | None:
    """Return the normalized endpoint reproducible from durable connection state."""

    candidate = (
        stored_override
        if stored_override is not None
        else provider_descriptor(provider_slug).default_base_url
    )
    return normalize_invocation_base_url(candidate)


def prioritized_model_ids_for_endpoint(
    provider_slug: str,
    base_url: str | None,
) -> tuple[str, ...]:
    """Return a presentation prefix without restricting endpoint membership."""

    normalized_url = normalize_invocation_base_url(base_url)
    if normalized_url is None:
        return ()
    endpoint_path = urlsplit(normalized_url).path.rstrip("/")
    descriptor = provider_descriptor(provider_slug)
    for priority in descriptor.endpoint_model_priorities:
        if priority.path == endpoint_path:
            return priority.model_ids
    return ()


__all__ = [
    "API_KEY_FIELD",
    "BASE_URL_FIELD",
    "PROVIDER_DESCRIPTORS",
    "CatalogStrategy",
    "CredentialFieldKind",
    "EndpointModelPriority",
    "ProviderCredentialField",
    "ProviderDescriptor",
    "durable_effective_base_url",
    "provider_descriptor",
    "provider_descriptors",
    "prioritized_model_ids_for_endpoint",
]
