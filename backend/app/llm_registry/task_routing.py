"""Closed task-selection and resolved-route domain contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.llm_registry.contracts import ApiKeySecret, ProviderModelRef
from app.llm_registry.model_context import CompactionThresholdSource
from doc_processing.llm_io.reasoning import ReasoningControlKind, ReasoningEffort


class LlmTaskKind(StrEnum):
    AGENT_CHAT = "agent_chat"
    STATEMENT_EXTRACTION = "statement_extraction"
    SUBAGENT_DEFAULT = "subagent_default"


@dataclass(frozen=True, slots=True)
class ResolvedLlmRoute:
    provider_slug: str
    adapter_family: str
    remote_model_id: str
    base_url: str
    api_key_secret: ApiKeySecret = field(repr=False)
    reasoning_effort: ReasoningEffort | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    context_limit_tokens: int | None = None
    effective_compaction_threshold_tokens: int | None = None
    compaction_threshold_source: CompactionThresholdSource | None = None

    @property
    def api_key(self) -> str:
        return self.api_key_secret.get_secret_value()

    @property
    def model_ref(self) -> ProviderModelRef:
        return ProviderModelRef(
            provider_slug=self.provider_slug,
            remote_model_id=self.remote_model_id,
        )
