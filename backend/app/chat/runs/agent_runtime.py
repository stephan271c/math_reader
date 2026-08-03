"""Runtime model override values carried from chat payloads into turn context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, cast

from pydantic.experimental.missing_sentinel import MISSING


class AdmittedAgentRuntimePayload(Protocol):
    """Normalized request fields whose route completeness is already validated."""

    agentModel: str | MISSING
    agentApiKey: str | MISSING
    agentProvider: str | MISSING
    agentBaseUrl: str | MISSING
    agentReasoningEffort: str | MISSING


@dataclass(frozen=True, slots=True)
class AgentRouteOverride:
    """Complete caller-selected model route."""

    model: str
    provider: str
    base_url: str


@dataclass(frozen=True, slots=True)
class AgentRuntimeOverride:
    """Optional per-run model settings supplied by the caller."""

    route: AgentRouteOverride | None = None
    api_key: str | None = field(default=None, repr=False)
    reasoning_effort: str | None = None

    @classmethod
    def from_admitted_payload(
        cls,
        payload: AdmittedAgentRuntimePayload,
    ) -> AgentRuntimeOverride:
        """Materialize runtime settings after request-field admission succeeds."""

        if payload.agentModel is MISSING:
            route = None
        else:
            route = AgentRouteOverride(
                model=payload.agentModel,
                provider=cast(str, payload.agentProvider),
                base_url=cast(str, payload.agentBaseUrl),
            )

        return cls(
            route=route,
            api_key=None if payload.agentApiKey is MISSING else payload.agentApiKey,
            reasoning_effort=(
                None
                if payload.agentReasoningEffort is MISSING
                else payload.agentReasoningEffort
            ),
        )
