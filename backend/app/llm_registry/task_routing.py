"""Closed task-selection and resolved-route domain contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal
from uuid import UUID

from app.llm_registry.contracts import ApiKeySecret, LlmModelIdentity
from doc_processing.llm_io.reasoning import ReasoningControlKind, ReasoningEffort


class LlmTaskKind(StrEnum):
    AGENT_CHAT = "agent_chat"
    STATEMENT_EXTRACTION = "statement_extraction"
    SUBAGENT_DEFAULT = "subagent_default"


@dataclass(frozen=True, slots=True)
class ResolvedLlmRoute:
    model_id: UUID | None
    provider_slug: str
    adapter_family: str
    remote_model_id: str
    base_url: str
    api_key_secret: ApiKeySecret = field(repr=False)
    reasoning_effort: ReasoningEffort | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    source: Literal["registry", "environment"] = "registry"

    @property
    def api_key(self) -> str:
        return self.api_key_secret.get_secret_value()


# Public boundary names share one model-identity value rather than wrapping it.
LlmModelRef = LlmModelIdentity
LlmRouteRef = LlmModelRef
