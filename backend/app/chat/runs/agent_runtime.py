"""Backend-owned model route values carried through chat admission."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.llm_registry.provenance import (
    ModelExecutionRef,
    model_execution_ref_from_route,
)
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.reasoning import ReasoningEffort


@dataclass(frozen=True, slots=True)
class AgentRuntimeOverride:
    """Secret-free requested route plus its backend-resolved execution route."""

    route_ref: ProviderModelRef | None = None
    reasoning_effort: ReasoningEffort | None = None
    resolved_route: ResolvedLlmRoute | None = field(default=None, repr=False)
    execution_ref: ModelExecutionRef | None = None

    def resolved(
        self,
        route: ResolvedLlmRoute,
        *,
        thinking_enabled: bool = False,
    ) -> "AgentRuntimeOverride":
        return AgentRuntimeOverride(
            route_ref=self.route_ref,
            reasoning_effort=self.reasoning_effort,
            resolved_route=route,
            execution_ref=model_execution_ref_from_route(
                route,
                thinking_enabled=thinking_enabled,
            ),
        )
