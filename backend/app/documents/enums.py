from enum import StrEnum


class DocumentStatus(StrEnum):
    """Persisted document pipeline state exposed through the API.

    These string values are stored in the database, so renames are compatibility
    changes rather than local refactors.
    """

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


class DocumentChatAnchorSource(StrEnum):
    """Persisted origin for a document/chat selection anchor."""

    manual = "manual"
    submitted_selection = "submitted_selection"
