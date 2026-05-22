from enum import StrEnum


class ChatMessageRole(StrEnum):
    context = "context"
    human = "human"
    ai = "ai"
