"""Application-owned descriptors for providers admitted to model settings."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from app.llm_registry.contracts import AdapterFamily


CredentialFieldKind = Literal["api_key", "base_url"]
CatalogStrategy = Literal["litellm", "manual"]


@dataclass(frozen=True, slots=True)
class ProviderCredentialField:
    """One deliberately supported field in a provider connection form."""

    kind: CredentialFieldKind
    label: str
    secret: bool
    required: bool = True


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

    def __post_init__(self) -> None:
        if self.catalog_strategy == "litellm" and (
            self.litellm_provider is None or not self.litellm_provider.strip()
        ):
            raise ValueError(
                "LiteLLM catalog providers require a nonblank LiteLLM provider mapping."
            )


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
        featured_order=4,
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
        featured_order=5,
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
        featured_order=6,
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
        featured_order=7,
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
        featured_order=8,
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
        featured_order=9,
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
        featured_order=10,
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


__all__ = [
    "API_KEY_FIELD",
    "BASE_URL_FIELD",
    "PROVIDER_DESCRIPTORS",
    "CatalogStrategy",
    "CredentialFieldKind",
    "ProviderCredentialField",
    "ProviderDescriptor",
    "provider_descriptor",
    "provider_descriptors",
]
