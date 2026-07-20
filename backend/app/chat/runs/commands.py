"""Typed service commands projected from validated chat HTTP requests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from uuid import UUID

from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.schemas import ActiveSelectionRequest, ChatThreadWorkspaceStateUpdate


@dataclass(frozen=True, slots=True)
class ChatWorkspaceInput:
    """Validated workspace values needed to replace a thread snapshot."""

    open_document_ids: tuple[UUID, ...]
    active_document_id: UUID | None
    page_by_document_id: Mapping[UUID, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "open_document_ids", tuple(self.open_document_ids))
        object.__setattr__(
            self,
            "page_by_document_id",
            MappingProxyType(dict(self.page_by_document_id)),
        )

    @classmethod
    def from_request(
        cls, request: ChatThreadWorkspaceStateUpdate
    ) -> ChatWorkspaceInput:
        return cls(
            open_document_ids=tuple(request.open_document_ids),
            active_document_id=request.active_document_id,
            page_by_document_id=request.page_by_document_id,
        )


class EditSelectionRequestKind(StrEnum):
    """Selection intent preserved between HTTP validation and DB admission."""

    OMITTED = "omitted"
    EXPLICIT_EMPTY = "explicit_empty"
    EXPLICIT_NONEMPTY = "explicit_nonempty"


@dataclass(frozen=True, slots=True)
class EditSelectionRequest:
    kind: EditSelectionRequestKind
    selections: tuple[ActiveSelectionRequest, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EditSelectionRequestKind):
            raise ValueError(f"unknown edit selection request kind: {self.kind!r}")
        selections = tuple(self.selections)
        object.__setattr__(self, "selections", selections)
        if self.kind is EditSelectionRequestKind.EXPLICIT_NONEMPTY:
            if not selections:
                raise ValueError("explicit non-empty selection intent requires values")
        elif selections:
            raise ValueError(f"{self.kind.value} selection intent cannot carry values")

    @classmethod
    def omitted(cls) -> EditSelectionRequest:
        return cls(EditSelectionRequestKind.OMITTED)

    @classmethod
    def explicit(
        cls, selections: Sequence[ActiveSelectionRequest]
    ) -> EditSelectionRequest:
        values = tuple(selections)
        return cls(
            EditSelectionRequestKind.EXPLICIT_NONEMPTY
            if values
            else EditSelectionRequestKind.EXPLICIT_EMPTY,
            values,
        )


@dataclass(frozen=True, slots=True)
class ChatSubmitCommand:
    message: str
    message_id: UUID
    selections: tuple[ActiveSelectionRequest, ...]
    workspace_state: ChatWorkspaceInput
    agent_runtime_override: AgentRuntimeOverride

    def __post_init__(self) -> None:
        object.__setattr__(self, "selections", tuple(self.selections))


@dataclass(frozen=True, slots=True)
class ChatRegenerateCommand:
    agent_runtime_override: AgentRuntimeOverride
    expected_assistant_message_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ChatEditCommand:
    message: str
    selection_request: EditSelectionRequest
    workspace_state: ChatWorkspaceInput
    agent_runtime_override: AgentRuntimeOverride

    @property
    def selections(self) -> tuple[ActiveSelectionRequest, ...]:
        return self.selection_request.selections
