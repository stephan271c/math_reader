from __future__ import annotations

from typing import Literal, cast


ModelDocumentStatus = Literal[
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
]

_SIMPLIFIED_STATUSES: set[str] = {
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
}

_OCR_MARKDOWN_STATUSES: set[str] = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexing_failed",
    "statement_failed",
}


def model_document_status(
    raw_status: str | None,
    *,
    has_ocr_markdown: bool = False,
    legacy_has_ocr: bool | None = None,
) -> ModelDocumentStatus:
    if raw_status in _SIMPLIFIED_STATUSES:
        return cast(ModelDocumentStatus, raw_status)
    if raw_status == "indexed":
        return "fully_indexed"
    if (
        raw_status in _OCR_MARKDOWN_STATUSES
        or has_ocr_markdown
        or legacy_has_ocr is True
    ):
        return "ocr_markdown_no_rag_chunks"
    return "no_ocr_markdown"


__all__ = ["ModelDocumentStatus", "model_document_status"]
