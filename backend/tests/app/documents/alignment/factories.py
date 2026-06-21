"""Shared construction helpers for document alignment tests."""

from __future__ import annotations

from typing import Any, Final

from app.documents.models import DocumentAlignmentPage
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    compute_ocr_markdown_sha256,
)

_OMITTED: Final = object()


def current_alignment_source_hashes(
    markdown_text: str = "Mapped markdown.",
) -> AlignmentSourceHashes:
    return AlignmentSourceHashes(
        ocr_markdown_sha256=compute_ocr_markdown_sha256(markdown_text),
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )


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
    source_hashes: AlignmentSourceHashes,
    mapped: bool = True,
) -> dict[str, Any]:
    line = valid_alignment_line_json(page_index)
    if not mapped:
        line["markdown_fragments"] = []
    return {
        "source_alignment_version": alignment_version,
        "source_hashes": source_hashes.as_alignment_json(),
        "page_index": page_index,
        "page": {"page_index": page_index, "width": 360.0, "height": 400.0},
        "lines": [line],
    }


def current_alignment_page(
    *,
    document_id: Any,
    page_index: int = 0,
    source_hashes: AlignmentSourceHashes,
    alignment_version: int = ALIGNMENT_VERSION,
    pdf_line_count: int = 1,
    mapped_line_count: int = 1,
    markdown_start_offset: int | None = 0,
    markdown_end_offset: int | None = 16,
    markdown_start_line: int | None = 1,
    markdown_end_line: int | None = 1,
    confidence: str | None = "high",
    alignment_json: Any = _OMITTED,
) -> DocumentAlignmentPage:
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=page_index,
        alignment_version=alignment_version,
        source_ocr_markdown_sha256=source_hashes.ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_hashes.ocr_blocks_sha256,
        source_pdf_sha256=source_hashes.source_pdf_sha256,
        pdf_line_count=pdf_line_count,
        mapped_line_count=mapped_line_count,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        confidence=confidence,
        alignment_json=(
            valid_alignment_shard_json(
                page_index,
                alignment_version=alignment_version,
                source_hashes=source_hashes,
                mapped=mapped_line_count > 0,
            )
            if alignment_json is _OMITTED
            else _alignment_json_with_current_metadata(
                alignment_json=alignment_json,
                page_index=page_index,
                alignment_version=alignment_version,
                source_hashes=source_hashes,
            )
        ),
    )


def _alignment_json_with_current_metadata(
    *,
    alignment_json: Any,
    page_index: int,
    alignment_version: int,
    source_hashes: AlignmentSourceHashes,
) -> Any:
    if not isinstance(alignment_json, dict):
        return alignment_json
    return {
        "source_alignment_version": alignment_version,
        "source_hashes": source_hashes.as_alignment_json(),
        "page_index": page_index,
        "page": {"page_index": page_index, "width": 360.0, "height": 400.0},
        **alignment_json,
    }
