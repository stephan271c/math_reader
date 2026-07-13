"""Runtime model override values carried from chat payloads into turn context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

from app.chat.schemas import ChatEditRequest, ChatRegenerateRequest, ChatRunRequest


class AgentRuntimeContextFields(TypedDict):
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: str | None
    agentBaseUrl: str | None
    agentReasoningEffort: str | None


@dataclass(frozen=True, slots=True)
class AgentRuntimeOverride:
    """Optional per-run model settings supplied by the caller."""

    model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    provider: str | None = None
    base_url: str | None = None
    reasoning_effort: str | None = None

    @classmethod
    def from_payload(
        cls,
        payload: ChatRunRequest | ChatRegenerateRequest | ChatEditRequest,
    ) -> AgentRuntimeOverride:
        """Normalize blank override fields so context consumers see absence."""

        return cls(
            model=_blank_to_none(payload.agentModel),
            api_key=_blank_to_none(payload.agentApiKey),
            provider=_blank_to_none(payload.agentProvider),
            base_url=_blank_to_none(payload.agentBaseUrl),
            reasoning_effort=_blank_to_none(payload.agentReasoningEffort),
        )

    def to_chat_context_fields(self) -> AgentRuntimeContextFields:
        return {
            "agentModel": self.model,
            "agentApiKey": self.api_key,
            "agentProvider": self.provider,
            "agentBaseUrl": self.base_url,
            "agentReasoningEffort": self.reasoning_effort,
        }


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    if not value.strip():
        return None
    return value
