"""Typed, secret-free contracts for LLM registry identities and discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from uuid import UUID

import httpx


AdapterFamily = Literal["zai", "openai", "openai_compatible", "openrouter", "anthropic"]
DiscoveryCapability = Literal["remote", "manual"]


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
