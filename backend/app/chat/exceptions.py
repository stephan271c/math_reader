"""HTTP error contracts raised by chat route and run boundaries."""

from __future__ import annotations

from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)


class ThreadNotFoundError(NotFoundError):
    code = "chat_thread_not_found"
    message = "Thread not found."


class ChatHistoryCursorInvalidError(UnprocessableEntityError):
    code = "chat_history_cursor_invalid"
    message = "Chat history cursor is invalid."


class ChatHistoryRevisionConflictError(ConflictError):
    code = "chat_history_revision_conflict"
    message = "Chat history revision is newer than the canonical thread."


class ChatHistoryRevisionGapError(ConflictError):
    code = "chat_history_revision_gap"
    message = "Chat history revision requires bounded cold hydration."


class ChatThreadIdempotencyConflictError(ConflictError):
    """The project-scoped creation key was used for another payload."""

    code = "chat_thread_idempotency_conflict"
    message = "The chat thread idempotency key was already used for another request."


class ChatThreadCreationReplayUnavailableError(ConflictError):
    """The key's original thread was durably deleted."""

    code = "chat_thread_creation_replay_unavailable"
    message = "The chat thread created by this idempotency key no longer exists."


class InvalidChatRegenerationError(ConflictError):
    """Raised when a human turn cannot be regenerated canonically."""

    code = "chat_invalid_regeneration_target"
    message = "Invalid chat regeneration target."


class InvalidChatEditError(ConflictError):
    """Raised when a human message cannot be edited into a new turn."""

    code = "chat_invalid_edit_target"
    message = "Invalid chat edit target."


class InvalidChatForkError(ConflictError):
    """Raised when a message cannot be used as a conversation fork point."""

    code = "chat_invalid_fork_target"
    message = "Invalid chat fork target."


class ChatCheckpointUnavailableError(ConflictError):
    """Raised when stored checkpoint history cannot support the requested replay."""

    code = "chat_checkpoint_unavailable"
    message = "Chat checkpoint history is unavailable."


class ChatTurnReplayUnavailableError(ConflictError):
    """Raised for legacy messages that predate turn_id-based replay."""

    code = "chat_turn_replay_unavailable"
    message = (
        "Cannot replay this turn because it was created before turn tracking was "
        "available."
    )


class ChatRunActiveError(ConflictError):
    """Raised when a canonical thread already owns a retained producer."""

    code = "chat_run_active"
    message = "A chat response is already running for this thread."


class ChatRunCapacityError(ServiceUnavailableError):
    """Raised before preparation when bounded process capacity is unavailable."""

    code = "chat_run_capacity_unavailable"
    message = "Chat response capacity is temporarily unavailable."


class ChatRunQuiescenceError(ServiceUnavailableError):
    """Raised when retained producers do not settle before destructive mutation."""

    code = "chat_run_quiescence_unavailable"
    message = "Chat execution could not be stopped safely. Please try again."


class ChatThreadNotFoundForAnchorError(UnprocessableEntityError):
    code = "chat_thread_not_found_for_anchor"
    message = "Chat thread not found."


class ChatMessageThreadMismatchError(UnprocessableEntityError):
    """Raised when anchor metadata references a message outside the target thread."""

    code = "chat_message_thread_mismatch"
    message = "Chat message does not belong to this thread."


class ChatCurrentPageInvalidError(UnprocessableEntityError):
    """Raised when current-page context cannot be tied to a valid project document."""

    code = "chat_current_page_invalid"
    message = "Current PDF page is invalid."


class ChatWorkspaceStateInvalidError(UnprocessableEntityError):
    """Raised when a thread workspace references invalid project documents."""

    code = "chat_workspace_state_invalid"
    message = "Thread workspace state is invalid."


class ChatSelectionContextInvalidError(UnprocessableEntityError):
    """Raised when any selected excerpt falls outside the thread project."""

    code = "chat_selection_context_invalid"
    message = "Chat selection context is invalid."


class ChatStreamCursorInvalidError(UnprocessableEntityError):
    """Raised when a retained byte cursor is not an admitted event boundary."""

    code = "chat_stream_cursor_invalid"
    message = "Chat stream cursor is invalid."
