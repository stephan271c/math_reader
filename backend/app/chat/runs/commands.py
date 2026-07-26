"""Typed service commands projected from validated chat HTTP requests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from uuid import UUID

from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.schemas import ActiveSelectionRequest


@dataclass(frozen=True, slots=True)
class OmittedEditSelections:
    """An edit that preserves the human message's stored selections."""


@dataclass(frozen=True, slots=True, init=False)
class ExplicitEditSelections[T]:
    """An edit that replaces stored selections with this immutable collection."""

    selections: tuple[T, ...]

    def __init__(self, selections: Sequence[T]) -> None:
        object.__setattr__(self, "selections", tuple(selections))


type EditSelectionIntent[T] = OmittedEditSelections | ExplicitEditSelections[T]


@dataclass(frozen=True, slots=True)
class ChatSubmitCommand:
    message: str
    message_id: UUID
    selections: tuple[ActiveSelectionRequest, ...]
    workspace_open_document_ids: tuple[UUID, ...]
    workspace_active_document_id: UUID | None
    workspace_page_by_document_id: Mapping[UUID, int]
    agent_runtime_override: AgentRuntimeOverride

    def __post_init__(self) -> None:
        object.__setattr__(self, "selections", tuple(self.selections))
        object.__setattr__(
            self,
            "workspace_open_document_ids",
            tuple(self.workspace_open_document_ids),
        )
        object.__setattr__(
            self,
            "workspace_page_by_document_id",
            MappingProxyType(dict(self.workspace_page_by_document_id)),
        )


@dataclass(frozen=True, slots=True)
class ChatRegenerateCommand:
    agent_runtime_override: AgentRuntimeOverride


@dataclass(frozen=True, slots=True)
class ChatEditCommand:
    message: str
    selection_intent: EditSelectionIntent[ActiveSelectionRequest]
    workspace_open_document_ids: tuple[UUID, ...]
    workspace_active_document_id: UUID | None
    workspace_page_by_document_id: Mapping[UUID, int]
    agent_runtime_override: AgentRuntimeOverride

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "workspace_open_document_ids",
            tuple(self.workspace_open_document_ids),
        )
        object.__setattr__(
            self,
            "workspace_page_by_document_id",
            MappingProxyType(dict(self.workspace_page_by_document_id)),
        )
