from enum import StrEnum


class DocumentStatus(StrEnum):
    uploaded = "uploaded"
    ocr_pending = "ocr_pending"
    ocr_ready = "ocr_ready"
    chunks_pending = "chunks_pending"
    indexed = "indexed"
    failed = "failed"


class ChatMessageRole(StrEnum):
    user = "user"
    assistant = "assistant"


class ChatRunStatus(StrEnum):
    running = "running"
    completed = "completed"
    failed = "failed"


class ChatRunType(StrEnum):
    chat = "chat"
    selection = "selection"
    resume = "resume"

