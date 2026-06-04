from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RagSourceOffsets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int | None = None
    end: int | None = None


class RagPdfRegionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(ge=0)
    bbox_2d: list[float] = Field(min_length=4, max_length=4)


class RagLineRegionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(ge=0)
    bbox_2d: list[float] | None = Field(default=None, min_length=4, max_length=4)
    global_line_index: int | None = None
    block_index: int | None = None
    line_index: int | None = None


class RagChunkDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    search_text: str | None = None
    source_offsets: RagSourceOffsets | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    markdown_start_line: int | None = None
    markdown_end_line: int | None = None
    page_start_index: int | None = None
    page_end_index: int | None = None
    page_indices: list[int] | None = None
    pdf_regions: list[RagPdfRegionDraft] = Field(default_factory=list)
    line_regions: list[RagLineRegionDraft] = Field(default_factory=list)
    statement_indices: list[int] | None = None
    math_spans: list[str] | None = None
    oversized: bool = False
    source_ocr_markdown_sha256: str | None = None
    source_ocr_blocks_sha256: str | None = None
    source_pdf_sha256: str | None = None
    chunker_version: str | None = None
    chunker_config: dict[str, Any] | None = None


class RagIndexingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_count: int = Field(ge=0)
    oversized_chunk_count: int | None = Field(default=None, ge=0)
    rag_manifest: dict[str, Any]
    chunks: list[RagChunkDraft]


def rag_indexing_draft_from_chunking_result(value: object) -> RagIndexingDraft:
    if not isinstance(value, Mapping):
        return RagIndexingDraft.model_validate(value)

    raw_chunks = value.get("chunks")
    chunks = (
        [_canonical_chunk_payload(chunk) for chunk in raw_chunks]
        if isinstance(raw_chunks, list)
        else raw_chunks
    )
    return RagIndexingDraft.model_validate(
        {
            "chunk_count": value.get("chunk_count"),
            "oversized_chunk_count": value.get("oversized_chunk_count"),
            "rag_manifest": value.get("rag_manifest"),
            "chunks": chunks,
        }
    )


def _canonical_chunk_payload(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    return {
        "chunk_id": value.get("chunk_id"),
        "text": value.get("text"),
        "search_text": value.get("search_text"),
        "source_offsets": _source_offsets_payload(value.get("source_offsets")),
        "markdown_start_offset": value.get("markdown_start_offset"),
        "markdown_end_offset": value.get("markdown_end_offset"),
        "markdown_start_line": value.get("markdown_start_line"),
        "markdown_end_line": value.get("markdown_end_line"),
        "page_start_index": value.get("page_start_index"),
        "page_end_index": value.get("page_end_index"),
        "page_indices": value.get("page_indices"),
        "pdf_regions": _region_payloads(
            value.get("pdf_regions"),
            keys=("page_index", "bbox_2d"),
        ),
        "line_regions": _region_payloads(
            value.get("line_regions"),
            keys=(
                "page_index",
                "bbox_2d",
                "global_line_index",
                "block_index",
                "line_index",
            ),
        ),
        "statement_indices": value.get("statement_indices"),
        "math_spans": value.get("math_spans"),
        "oversized": value.get("oversized", False),
        "source_ocr_markdown_sha256": value.get("source_ocr_markdown_sha256"),
        "source_ocr_blocks_sha256": value.get("source_ocr_blocks_sha256"),
        "source_pdf_sha256": value.get("source_pdf_sha256"),
        "chunker_version": value.get("chunker_version"),
        "chunker_config": value.get("chunker_config"),
    }


def _source_offsets_payload(value: object) -> object:
    if value is None or not isinstance(value, Mapping):
        return value
    return {
        "start": value.get("start"),
        "end": value.get("end"),
    }


def _region_payloads(value: object, *, keys: tuple[str, ...]) -> object:
    if value is None:
        return []
    if not isinstance(value, list):
        return value
    return [
        {key: item.get(key) for key in keys} if isinstance(item, Mapping) else item
        for item in value
    ]
