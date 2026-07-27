"""Chat enum values persisted by the database and exposed through the API."""

from enum import StrEnum


class ChatMessageRole(StrEnum):
    """Visible conversation message roles."""

    human = "human"
    ai = "ai"
