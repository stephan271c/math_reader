"""Shared construction helpers for document alignment tests."""

from __future__ import annotations

from typing import Any, Final
from uuid import UUID

from app.documents.models import DocumentAlignmentPage
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
)

_OMITTED: Final = object()


def current_pipeline_generation_id() -> UUID:
    return UUID("00000000-0000-4000-8000-000000000001")


def valid_alignment_line_json(page_index: int = 0) -> dict[str, Any]:
    return {
        "global_line_index": 0,
        "page_index": page_index,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0.0, 0.0, 100.0, 20.0],
        "text": "Mapped markdown.",
        "markdown_fragments": [
            {
                "markdown_offsets": {"start": 0, "end": 16},
                "sentence_indices": [0],
            }
        ],
    }


def valid_alignment_shard_json(
    page_index: int = 0,
    *,
    alignment_version: int = ALIGNMENT_VERSION,
    mapped: bool = True,
) -> dict[str, Any]:
    return {
        "version": ALIGNMENT_SHARD_VERSION,
        "mappings": (
            [
                {
                    "markdown_start": 0,
                    "markdown_end": 16,
                    "global_pdf_line_index": page_index,
                }
            ]
            if mapped
            else []
        ),
    }


def valid_pdf_line_index(page_count: int = 1) -> PdfLineIndex:
    return PdfLineIndex(
        pages=[
            PdfPageMeta(page_index=page_index, width=360.0, height=400.0)
            for page_index in range(page_count)
        ],
        lines=[
            PdfLine(
                page_index=page_index,
                block_index=0,
                line_index=0,
                global_line_index=page_index,
                bbox_2d=PdfRect(0.0, 0.0, 100.0, 20.0),
                text="Mapped markdown.",
                norm=normalize_geometry_match_text("Mapped markdown."),
            )
            for page_index in range(page_count)
        ],
    )


def current_alignment_page(
    *,
    document_id: Any,
    page_index: int = 0,
    pipeline_generation_id: UUID = current_pipeline_generation_id(),
    alignment_version: int = ALIGNMENT_VERSION,
    pdf_line_count: int = 1,
    mapped_line_count: int = 1,
    markdown_start_offset: int | None = 0,
    markdown_end_offset: int | None = 16,
    markdown_start_line: int | None = 1,
    markdown_end_line: int | None = 1,
    confidence: str | None = "high",
    ocr_revision: int = 0,
    alignment_json: Any = _OMITTED,
) -> DocumentAlignmentPage:
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=page_index,
        alignment_version=alignment_version,
        pipeline_generation_id=pipeline_generation_id,
        ocr_revision=ocr_revision,
        alignment_json=(
            valid_alignment_shard_json(
                page_index,
                alignment_version=alignment_version,
                mapped=mapped_line_count > 0,
            )
            if alignment_json is _OMITTED
            else _alignment_json_with_current_metadata(
                alignment_json=alignment_json,
                page_index=page_index,
                alignment_version=alignment_version,
            )
        ),
    )


def _alignment_json_with_current_metadata(
    *,
    alignment_json: Any,
    page_index: int,
    alignment_version: int,
) -> Any:
    if not isinstance(alignment_json, dict):
        return alignment_json
    return {"version": ALIGNMENT_SHARD_VERSION, "mappings": [], **alignment_json}
