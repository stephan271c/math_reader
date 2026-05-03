from enum import StrEnum


class DocumentStatus(StrEnum):
    uploaded = "uploaded"
    ocr_pending = "ocr_pending"
    ocr_ready = "ocr_ready"
    chunks_pending = "chunks_pending"
    indexed = "indexed"
    failed = "failed"


class ChatMessageRole(StrEnum):
    human = "human"
    ai = "ai"
