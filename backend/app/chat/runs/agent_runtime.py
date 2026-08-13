"""Backend-owned model route values carried through chat admission."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.llm_registry.provenance import (
    ModelExecutionRef,
    model_execution_ref_from_route,
)
from app.llm_registry.task_routing import LlmRouteRef, ResolvedLlmRoute


@dataclass(frozen=True, slots=True)
class AgentRouteOverride:
    """Decode-only compatibility value for non-HTTP callers during cutover."""

    model: str
    provider: str
    base_url: str


@dataclass(frozen=True, slots=True)
class AgentRuntimeOverride:
    """Secret-free requested route plus its backend-resolved execution route."""

    route_ref: LlmRouteRef | None = None
    resolved_route: ResolvedLlmRoute | None = field(default=None, repr=False)
    execution_ref: ModelExecutionRef | None = None
    route: AgentRouteOverride | None = None
    api_key: str | None = field(default=None, repr=False)
    reasoning_effort: str | None = None

    def resolved(
        self,
        route: ResolvedLlmRoute,
        *,
        thinking_enabled: bool = False,
    ) -> "AgentRuntimeOverride":
        return AgentRuntimeOverride(
            route_ref=self.route_ref,
            resolved_route=route,
            execution_ref=model_execution_ref_from_route(
                route,
                thinking_enabled=thinking_enabled,
            ),
        )
