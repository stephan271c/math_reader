"""Chat enum values persisted by the database and exposed through the API."""

from enum import StrEnum


class ChatMessageRole(StrEnum):
    """Message roles that distinguish visible history from context sidecars."""

    context = "context"
    human = "human"
    ai = "ai"
