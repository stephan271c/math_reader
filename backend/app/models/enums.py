from enum import StrEnum


class DocumentStatus(StrEnum):
    uploaded = "uploaded"
    ocr_pending = "ocr_pending"
    ocr_ready = "ocr_ready"
    statements_pending = "statements_pending"
    statements_ready = "statements_ready"
    indexing_pending = "indexing_pending"
    chunks_pending = "chunks_pending"
    indexed = "indexed"
    failed = "failed"
    statement_failed = "statement_failed"
    indexing_failed = "indexing_failed"


class ChatMessageRole(StrEnum):
    human = "human"
    ai = "ai"
