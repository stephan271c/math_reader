from enum import StrEnum
from typing import Literal


MetadataTaskStatus = Literal["pending", "running", "succeeded", "failed"]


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


class RAGIndexingState(StrEnum):
    """Durable lifecycle of the current source-fenced RAG generation."""

    queued = "queued"
    active = "active"
    completed = "completed"
    interrupted = "interrupted"


class StatementExtractionProtocolProvenance(StrEnum):
    """Actual protocol set used by one published statement extraction."""

    chat_completions = "chat_completions"
    responses = "responses"
    mixed = "mixed"


class DocumentChatAnchorSource(StrEnum):
    """Persisted origin for a document/chat selection anchor."""

    manual = "manual"
    submitted_selection = "submitted_selection"
    thread_anchor = "thread_anchor"
