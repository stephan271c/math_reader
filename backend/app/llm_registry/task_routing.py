"""Closed task-selection and resolved-route domain contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.llm_registry.contracts import ApiKeySecret, ApiProtocol, ProviderModelRef
from app.llm_registry.model_context import ResolvedModelContext
from doc_processing.llm_io.reasoning import ReasoningControlKind, ReasoningEffort


class LlmTaskKind(StrEnum):
    AGENT_CHAT = "agent_chat"
    STATEMENT_EXTRACTION = "statement_extraction"
    SUBAGENT_DEFAULT = "subagent_default"
    TITLE_GENERATION = "title_generation"


@dataclass(frozen=True, slots=True)
class ResolvedLlmRoute:
    provider_slug: str
    adapter_family: str
    remote_model_id: str
    base_url: str
    api_key_secret: ApiKeySecret = field(repr=False)
    api_protocol: ApiProtocol = "chat_completions"
    reasoning_effort: ReasoningEffort | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    model_context: ResolvedModelContext | None = None

    @property
    def api_key(self) -> str:
        return self.api_key_secret.get_secret_value()

    @property
    def model_ref(self) -> ProviderModelRef:
        return ProviderModelRef(
            provider_slug=self.provider_slug,
            remote_model_id=self.remote_model_id,
        )
