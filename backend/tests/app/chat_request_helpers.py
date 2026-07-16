from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatCheckpointHistory
from app.chat.schemas import ChatEditRequest, ChatRunRequest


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


def chat_run_request(
    *,
    message: str,
    **kwargs: Any,
) -> ChatRunRequest:
    """Build a submit payload with a caller-owned identity for service tests."""

    message_id = kwargs.pop("message_id", uuid4())
    selections = kwargs.pop("selections", [])
    workspace_state = kwargs.pop("workspaceState", empty_workspace_state_payload())
    return ChatRunRequest(
        message=message,
        message_id=message_id,
        selections=selections,
        workspaceState=workspace_state,
        **kwargs,
    )


def chat_edit_request(*, message: str, **kwargs: Any) -> ChatEditRequest:
    """Build an edit payload with an explicit empty command workspace."""

    workspace_state = kwargs.pop("workspaceState", empty_workspace_state_payload())
    return ChatEditRequest(
        message=message,
        workspaceState=workspace_state,
        **kwargs,
    )
