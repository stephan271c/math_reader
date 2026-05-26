from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError, UnprocessableEntityError


class ThreadNotFoundError(NotFoundError):
    detail = "Thread not found."


class InvalidChatRerunError(ConflictError):
    pass


class InvalidChatEditError(ConflictError):
    pass


class ChatCheckpointUnavailableError(ConflictError):
    pass


class ChatTurnReplayUnavailableError(ConflictError):
    detail = (
        "Cannot replay this turn because it was created before turn tracking was "
        "available."
    )


class ChatTurnConflictError(ConflictError):
    detail = "Thread is busy. Wait for the active chat turn to finish."


class ChatThreadNotFoundForAnchorError(UnprocessableEntityError):
    detail = "Chat thread not found."


class ChatMessageThreadMismatchError(UnprocessableEntityError):
    detail = "Chat message does not belong to this thread."
