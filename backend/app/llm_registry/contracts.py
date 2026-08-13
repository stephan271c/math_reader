"""Typed, secret-free contracts for LLM registry identities and discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from uuid import UUID

import httpx


AdapterFamily = Literal["zai", "openai", "openai_compatible", "openrouter", "anthropic"]
DiscoveryCapability = Literal["remote", "manual"]
_MAX_REMOTE_MODEL_ID_LENGTH = 512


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
class LlmRouteIdentity:
    """Globally unambiguous registry route selected by three stable IDs."""

    provider_id: UUID
    credential_id: UUID
    model_id: UUID


@dataclass(frozen=True, slots=True)
class DiscoveryCredential:
    provider_slug: str
    base_url: str
    authentication_kind: str
    secret_json: dict[str, Any] = field(repr=False)


@dataclass(frozen=True, slots=True)
class DiscoveredModel:
    remote_model_id: str
    display_name: str
    capability_hints: dict[str, Any] = field(default_factory=dict)
    context_limit: int | None = None
    output_limit: int | None = None


class ModelDiscoveryAdapter(Protocol):
    async def discover(
        self, credential: DiscoveryCredential, *, client: httpx.AsyncClient
    ) -> tuple[DiscoveredModel, ...]: ...
