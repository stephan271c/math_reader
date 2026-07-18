"""Collapse document pipeline statuses into model-visible availability states."""

from __future__ import annotations

from typing import Literal, TypeGuard


ModelDocumentStatus = Literal[
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
]

MODEL_DOCUMENT_STATUS_VALUES: frozenset[ModelDocumentStatus] = frozenset(
    {
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    }
)

# These pipeline states expose OCR markdown even when RAG chunks are not ready.
_OCR_MARKDOWN_STATUSES: set[str] = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexing_failed",
    "statement_failed",
}


def is_model_document_status(value: object) -> TypeGuard[ModelDocumentStatus]:
    """Return whether a runtime value is an exact model-visible status."""

    return isinstance(value, str) and value in MODEL_DOCUMENT_STATUS_VALUES


def model_document_status(
    raw_status: str | None,
    *,
    has_ocr_markdown: bool = False,
) -> ModelDocumentStatus:
    if is_model_document_status(raw_status):
        return raw_status
    if raw_status == "indexed":
        return "fully_indexed"
    if raw_status in _OCR_MARKDOWN_STATUSES or has_ocr_markdown:
        return "ocr_markdown_no_rag_chunks"
    return "no_ocr_markdown"


__all__ = [
    "MODEL_DOCUMENT_STATUS_VALUES",
    "ModelDocumentStatus",
    "is_model_document_status",
    "model_document_status",
]
