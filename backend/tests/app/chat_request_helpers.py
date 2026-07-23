from __future__ import annotations

from collections.abc import Mapping, Sequence
from uuid import UUID, uuid4

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatCheckpointHistory
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
    ChatWorkspaceInput,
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


def chat_workspace_input(
    *,
    open_document_ids: Sequence[UUID] = (),
    active_document_id: UUID | None = None,
    page_by_document_id: Mapping[UUID, int] | None = None,
) -> ChatWorkspaceInput:
    """Build the immutable workspace value consumed by chat commands."""

    return ChatWorkspaceInput(
        open_document_ids=tuple(open_document_ids),
        active_document_id=active_document_id,
        page_by_document_id=page_by_document_id or {},
    )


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
    workspace_state: ChatWorkspaceInput | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatSubmitCommand:
    """Build the actual command consumed by submit service methods."""

    return ChatSubmitCommand(
        message=message,
        message_id=message_id or uuid4(),
        selections=tuple(selections),
        workspace_state=workspace_state or chat_workspace_input(),
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )


def chat_edit_command(
    *,
    message: str,
    selection_intent: EditSelectionIntent[
        ActiveSelectionRequest
    ] = OmittedEditSelections(),
    workspace_state: ChatWorkspaceInput | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatEditCommand:
    """Build the actual command consumed by Edit service methods."""

    return ChatEditCommand(
        message=message,
        selection_intent=selection_intent,
        workspace_state=workspace_state or chat_workspace_input(),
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
