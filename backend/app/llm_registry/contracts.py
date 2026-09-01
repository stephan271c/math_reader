"""Typed, secret-free contracts for LLM registry identities and discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict
from urllib.parse import urlsplit
import httpx

if TYPE_CHECKING:
    from app.llm_registry.model_capabilities import ModelCapabilities

from doc_processing.llm_io.api_protocol import (
    ApiProtocol as ApiProtocol,
    admit_api_protocol as admit_api_protocol,
)


AdapterFamily = Literal["zai", "openai", "openai_compatible", "openrouter", "anthropic"]
DiscoveryCapability = Literal["remote", "manual"]
_MAX_REMOTE_MODEL_ID_LENGTH = 512
_MAX_PROVIDER_SLUG_LENGTH = 64
_MAX_BASE_URL_LENGTH = 2048


def admit_provider_slug(value: object) -> str:
    """Return one exact bounded provider identity."""

    if not isinstance(value, str):
        raise ValueError("provider slug must be a string")
    admitted = value.strip()
    if not admitted or "\x00" in admitted or len(admitted) > _MAX_PROVIDER_SLUG_LENGTH:
        raise ValueError("provider slug is invalid")
    return admitted


def admit_http_base_url(value: object) -> str | None:
    """Admit a secret-free HTTP(S) base URL after the established outer trim."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("base URL must be a string")
    admitted = value.strip()
    if not admitted:
        return None
    if (
        "\x00" in admitted
        or len(admitted) > _MAX_BASE_URL_LENGTH
        or any(character.isspace() for character in admitted)
    ):
        raise ValueError("base URL is invalid")
    try:
        parsed = urlsplit(admitted)
        _ = parsed.port
    except ValueError:
        raise ValueError("base URL is invalid") from None
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        raise ValueError(
            "base URL must be HTTP(S) without credentials, query, or fragment"
        )
    normalized_path = parsed.path.rstrip("/")
    if normalized_path.endswith("/responses") or normalized_path.endswith(
        "/chat/completions"
    ):
        raise ValueError(
            "base URL must not include /responses or /chat/completions; "
            "enter the provider base URL"
        )
    return admitted


def normalize_invocation_base_url(value: object) -> str | None:
    """Return the sole canonical base-URL form used for provider invocation."""

    admitted = admit_http_base_url(value)
    return None if admitted is None else admitted.rstrip("/")


def admit_remote_model_id(value: object) -> str:
    """Return the exact durable remote identity accepted by the registry."""

    if not isinstance(value, str):
        raise ValueError("remote model ID must be a string")
    admitted = value.strip()
    if (
        not admitted
        or "\x00" in admitted
        or len(admitted) > _MAX_REMOTE_MODEL_ID_LENGTH
    ):
        raise ValueError("remote model ID is invalid")
    return admitted


@dataclass(frozen=True, slots=True)
class ProviderModelRef:
    """Secret-free symbolic identity resolved against current provider state."""

    provider_slug: str
    remote_model_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "provider_slug",
            admit_provider_slug(self.provider_slug),
        )
        object.__setattr__(
            self,
            "remote_model_id",
            admit_remote_model_id(self.remote_model_id),
        )


@dataclass(frozen=True, slots=True)
class ApiKeySecret:
    """One typed API-key value whose representation never reveals the key."""

    _value: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self._value, str) or not self._value.strip():
            raise ValueError("API key must be a non-blank string.")

    def get_secret_value(self) -> str:
        return self._value


@dataclass(frozen=True, slots=True)
class DiscoveryCredential:
    provider_slug: str
    base_url: str
    api_key: ApiKeySecret = field(repr=False)


class ProviderReasoningHints(TypedDict, total=False):
    reasoning_control: object
    supported_parameters: list[str]


def _empty_provider_reasoning_hints() -> ProviderReasoningHints:
    return {}


@dataclass(frozen=True, slots=True)
class DiscoveredModel:
    remote_model_id: str
    display_name: str
    provider_reasoning_hints: ProviderReasoningHints = field(
        default_factory=_empty_provider_reasoning_hints
    )
    published_api_protocol: ApiProtocol | None = None
    published_capabilities: ModelCapabilities | None = None
    published_capabilities_unsupported: bool = False

    def __post_init__(self) -> None:
        if self.published_capabilities_unsupported and (
            self.published_capabilities is not None
            or self.published_api_protocol is not None
        ):
            raise ValueError(
                "A discovered model cannot be both supported and explicitly unsupported."
            )


class ModelDiscoveryAdapter(Protocol):
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]: ...
