"""Build persisted RAG chunk payloads from markdown, statements, and alignment.

Accepted statement/proof ranges are independent atomic spans. Alignment resolves
chunk geometry after planning; statement rows never provide geometry fallbacks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from doc_processing.markdown.planning import (
    DEFAULT_BOUNDARY_PRIORITY,
    ProtectedSpan,
    build_chunk_plan,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.text_spans import SupportsSpanBounds

from app.rag.chunking.parsed_statement_metadata import (
    ParsedStatementMetadata,
    ProtectedLocationAtom,
    parse_statement_metadata_from_records,
)
from app.statement_index.schemas import RAGStatementSourceRecord, StatementIndexRecord

from .contracts import (
    RagChunkerSnapshot,
    RAGChunkingConfig,
)

CHUNKER_VERSION = "1"
_BOUNDARY_PRIORITY = DEFAULT_BOUNDARY_PRIORITY
_IntervalT = TypeVar("_IntervalT")


@dataclass(frozen=True, slots=True)
class RAGChunkBuildResult:
    """Versioned chunker snapshot and chunks."""

    chunker: RagChunkerSnapshot
    chunks: tuple[dict[str, Any], ...]


def _statement_location_atoms(
    statement_metadata: Sequence[ParsedStatementMetadata],
) -> list[ProtectedLocationAtom]:
    """Flatten independently supported statement/proof evidence atoms."""

    return sorted(
        (atom for metadata in statement_metadata for atom in metadata.protected_atoms),
        key=lambda atom: (
            atom.span.start,
            atom.span.end,
            atom.owner_statement_index,
            atom.source_kind,
        ),
    )


def _sweep_overlaps(
    spans: Sequence[SupportsSpanBounds],
    intervals: Sequence[_IntervalT],
    *,
    span_for_interval: Callable[[_IntervalT], SupportsSpanBounds],
) -> list[list[_IntervalT]]:
    """Return half-open overlaps for ordered output spans in bounded passes."""

    ordered = sorted(
        ((span_for_interval(interval), interval) for interval in intervals),
        key=lambda item: (item[0].start, item[0].end),
    )
    active: list[tuple[SupportsSpanBounds, _IntervalT]] = []
    cursor = 0
    overlaps_by_span: list[list[_IntervalT]] = []
    for span in spans:
        active = [item for item in active if item[0].end > span.start]
        while cursor < len(ordered):
            interval_span, interval = ordered[cursor]
            if interval_span.start >= span.end:
                break
            if interval_span.end > span.start:
                active.append((interval_span, interval))
            cursor += 1
        overlaps_by_span.append(
            [
                interval
                for interval_span, interval in active
                if interval_span.start < span.end and interval_span.end > span.start
            ]
        )
    return overlaps_by_span


def run_rag_chunking(
    *,
    markdown_text: str,
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    config: RAGChunkingConfig,
) -> RAGChunkBuildResult:
    """Build one focused processing result from validated chunker inputs."""

    text = markdown_text
    chunker = RagChunkerSnapshot(version=CHUNKER_VERSION, config=config)
    if not text.strip():
        return RAGChunkBuildResult(
            chunker=chunker,
            chunks=(),
        )
    statement_metadata = parse_statement_metadata_from_records(
        statement_records,
        document_markdown=text,
    )
    statement_atoms = _statement_location_atoms(statement_metadata)
    statement_protected_spans = [
        ProtectedSpan(
            atom.span.start,
            atom.span.end,
            f"selected_{atom.source_kind}",
            {
                "statement_index": atom.owner_statement_index,
                "source_kind": atom.source_kind,
            },
        )
        for atom in statement_atoms
    ]
    chunk_plan = build_chunk_plan(
        text,
        max_chars=config.max_chars,
        min_chunk_chars=config.min_chunk_chars,
        boundary_priority=_BOUNDARY_PRIORITY,
        extra_protected_spans=statement_protected_spans,
    )
    spans = chunk_plan.spans
    statement_overlaps_by_chunk = _sweep_overlaps(
        spans,
        statement_atoms,
        span_for_interval=lambda atom: atom.span,
    )

    chunks: list[dict[str, Any]] = []
    for idx, (span, overlapping_statement_atoms) in enumerate(
        zip(spans, statement_overlaps_by_chunk, strict=True),
        start=1,
    ):
        chunk_text = text[span.start : span.end]
        statement_indices = sorted(
            {atom.owner_statement_index for atom in overlapping_statement_atoms}
        )
        parts_by_statement_index: dict[int, set[str]] = {}
        for atom in overlapping_statement_atoms:
            parts_by_statement_index.setdefault(atom.owner_statement_index, set()).add(
                atom.source_kind
            )
        statement_part_memberships = [
            {
                "statement_index": statement_index,
                "parts": [
                    part
                    for part in ("statement", "proof")
                    if part in parts_by_statement_index[statement_index]
                ],
            }
            for statement_index in statement_indices
        ]
        chunks.append(
            {
                "chunk_id": f"chunk_{idx:03d}",
                "text": chunk_text,
                "search_text": normalize_search_text(chunk_text),
                "markdown_start_offset": span.start,
                "markdown_end_offset": span.end,
                "statement_part_memberships": statement_part_memberships,
            }
        )
    return RAGChunkBuildResult(
        chunker=chunker,
        chunks=tuple(chunks),
    )


def build_rag_chunks(
    text: str,
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    """Build chunk payloads without transient diagnostics or persistence identity.

    This is the lightweight contract used by callers that do not persist a
    chunking run. Ranking is intentionally absent; database search and fallback
    ranking operate on the emitted payloads later.
    """
    config = RAGChunkingConfig(max_chars=max_chars, min_chunk_chars=min_chunk_chars)
    result = run_rag_chunking(
        markdown_text=text,
        statement_records=statement_records,
        config=config,
    )
    return list(result.chunks)
