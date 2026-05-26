from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError, UnprocessableEntityError


class ThreadNotFoundError(NotFoundError):
    code = "chat_thread_not_found"
    message = "Thread not found."


class InvalidChatRerunError(ConflictError):
    code = "chat_invalid_rerun_target"
    message = "Invalid chat rerun target."


class InvalidChatEditError(ConflictError):
    code = "chat_invalid_edit_target"
    message = "Invalid chat edit target."


class ChatCheckpointUnavailableError(ConflictError):
    code = "chat_checkpoint_unavailable"
    message = "Chat checkpoint history is unavailable."


class ChatTurnReplayUnavailableError(ConflictError):
    code = "chat_turn_replay_unavailable"
    message = (
        "Cannot replay this turn because it was created before turn tracking was "
        "available."
    )


class ChatTurnConflictError(ConflictError):
    code = "chat_turn_conflict"
    message = "Thread is busy. Wait for the active chat turn to finish."


class ChatThreadNotFoundForAnchorError(UnprocessableEntityError):
    code = "chat_thread_not_found_for_anchor"
    message = "Chat thread not found."


class ChatMessageThreadMismatchError(UnprocessableEntityError):
    code = "chat_message_thread_mismatch"
    message = "Chat message does not belong to this thread."


class ChatCurrentPageInvalidError(UnprocessableEntityError):
    code = "chat_current_page_invalid"
    message = "Current PDF page is invalid."
