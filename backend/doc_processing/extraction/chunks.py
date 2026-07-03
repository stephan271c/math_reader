"""Build statement-extraction chunks while preserving source offsets.

Chunk offsets are zero-based, half-open markdown character spans. The pipeline
uses them to translate chunk-local statement matches back to document offsets,
so splitting must never drift from the original markdown text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from doc_processing.markdown.splitting import (
    parse_markdown_structure,
    split_markdown_structure_to_chunks,
)

from .contracts import _DEFAULT_CHUNK_LIMIT


@dataclass(slots=True, frozen=True)
class MarkdownChunk:
    chunk_id: str
    source_text: str
    start: int
    end: int
    metadata: dict[str, Any]


def build_markdown_chunks(
    markdown_text: str, *, limit: int = _DEFAULT_CHUNK_LIMIT
) -> list[MarkdownChunk]:
    if not markdown_text.strip():
        raise ValueError("OCR markdown output is empty.")

    structure = parse_markdown_structure(markdown_text)
    split_chunks = split_markdown_structure_to_chunks(structure, limit=limit)
    chunks: list[MarkdownChunk] = []
    for idx, split_chunk in enumerate(split_chunks, start=1):
        if (
            markdown_text[split_chunk.source_start : split_chunk.source_end]
            != split_chunk.source_text
        ):
            raise ValueError(
                f"Extraction chunk {idx} source offsets do not match the source markdown."
            )
        chunk_id = f"chunk_{idx:03d}"
        chunks.append(
            MarkdownChunk(
                chunk_id=chunk_id,
                source_text=split_chunk.source_text,
                start=split_chunk.source_start,
                end=split_chunk.source_end,
                metadata=split_chunk.metadata,
            )
        )
    return chunks
