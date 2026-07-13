from __future__ import annotations

from uuid import UUID

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatCheckpointHistory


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
