from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict
from uuid import UUID, uuid4

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatCheckpointHistory
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
    EditSelectionIntent,
    OmittedEditSelections,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.schemas import ActiveSelectionRequest


def empty_workspace_state_payload() -> dict[str, object]:
    return {
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }


class NoopChatCheckpointHistory:
    """Typed test dependency that rejects unexpected checkpoint reads."""

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        canonical_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None:
        del thread_id, turn_id, canonical_assistant
        raise AssertionError("This test did not configure checkpoint history reads.")

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        del thread_id, assistant_message
        raise AssertionError("This test did not configure checkpoint history reads.")


def checkpoint_history_dependency(
    *, checkpoint_history: ChatCheckpointHistory | None = None
) -> ChatCheckpointHistory:
    """Return the explicit process-local dependency used by service tests."""

    if checkpoint_history is not None:
        return checkpoint_history
    return NoopChatCheckpointHistory()


class WorkspaceCommandFields(TypedDict):
    workspace_open_document_ids: tuple[UUID, ...]
    workspace_active_document_id: UUID | None
    workspace_page_by_document_id: Mapping[UUID, int]


def workspace_command_fields(
    *,
    open_document_ids: Sequence[UUID] = (),
    active_document_id: UUID | None = None,
    page_by_document_id: Mapping[UUID, int] | None = None,
) -> WorkspaceCommandFields:
    """Build direct immutable-workspace command arguments for service tests."""

    return {
        "workspace_open_document_ids": tuple(open_document_ids),
        "workspace_active_document_id": active_document_id,
        "workspace_page_by_document_id": page_by_document_id or {},
    }


def selection_requests(
    *payloads: ActiveSelectionRequest | Mapping[str, object],
) -> tuple[ActiveSelectionRequest, ...]:
    """Admit explicit selection fixtures into their command-carried type."""

    return tuple(
        payload
        if isinstance(payload, ActiveSelectionRequest)
        else ActiveSelectionRequest.model_validate(payload)
        for payload in payloads
    )


def chat_submit_command(
    *,
    message: str,
    message_id: UUID | None = None,
    selections: Sequence[ActiveSelectionRequest] = (),
    workspace_open_document_ids: Sequence[UUID] = (),
    workspace_active_document_id: UUID | None = None,
    workspace_page_by_document_id: Mapping[UUID, int] | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatSubmitCommand:
    """Build the actual command consumed by submit service methods."""

    return ChatSubmitCommand(
        message=message,
        message_id=message_id or uuid4(),
        selections=tuple(selections),
        workspace_open_document_ids=tuple(workspace_open_document_ids),
        workspace_active_document_id=workspace_active_document_id,
        workspace_page_by_document_id=workspace_page_by_document_id or {},
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )


def chat_edit_command(
    *,
    message: str,
    selection_intent: EditSelectionIntent[
        ActiveSelectionRequest
    ] = OmittedEditSelections(),
    workspace_open_document_ids: Sequence[UUID] = (),
    workspace_active_document_id: UUID | None = None,
    workspace_page_by_document_id: Mapping[UUID, int] | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatEditCommand:
    """Build the actual command consumed by Edit service methods."""

    return ChatEditCommand(
        message=message,
        selection_intent=selection_intent,
        workspace_open_document_ids=tuple(workspace_open_document_ids),
        workspace_active_document_id=workspace_active_document_id,
        workspace_page_by_document_id=workspace_page_by_document_id or {},
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )


def chat_regenerate_command(
    *,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatRegenerateCommand:
    """Build the actual command consumed by regeneration service methods."""

    return ChatRegenerateCommand(
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )
