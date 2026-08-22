"""Closed task-selection and resolved-route domain contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import UUID

from doc_processing.llm_io.reasoning import ReasoningControlKind, ReasoningEffort


class LlmTaskKind(StrEnum):
    AGENT_CHAT = "agent_chat"
    STATEMENT_EXTRACTION = "statement_extraction"
    SUBAGENT_DEFAULT = "subagent_default"


@dataclass(frozen=True, slots=True)
class LlmRouteRef:
    provider_id: UUID
    model_id: UUID


@dataclass(frozen=True, slots=True)
class ResolvedLlmRoute:
    provider_id: UUID | None
    model_id: UUID | None
    provider_slug: str
    adapter_family: str
    remote_model_id: str
    base_url: str
    authentication_kind: str
    secret_json: dict[str, Any] = field(repr=False)
    reasoning_effort: ReasoningEffort | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    source: str = "registry"

    @property
    def api_key(self) -> str | None:
        value = self.secret_json.get("api_key")
        return value if isinstance(value, str) and value else None
