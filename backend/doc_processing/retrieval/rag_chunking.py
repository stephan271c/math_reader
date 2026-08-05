"""Build persisted RAG chunk payloads from markdown, statements, and layout.

Chunk dictionaries are the handoff to the app retrieval layer. Independent
canonical and eligible best-effort location atoms protect only their supported
statement/proof spans; gaps between atoms retain ordinary chunk boundaries. Chunks preserve
zero-based half-open markdown offsets for citations, expose one-based markdown
line numbers for UI citation metadata, and carry normalized text used by
PostgreSQL FTS or explicit dev/test fallbacks downstream.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from app.statement_index.schemas import RAGStatementSourceRecord, StatementIndexRecord
from .contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagLocationAtomDiagnosticsSnapshot,
    RagLocationAtomSizeDistribution,
    RagSkippedStatementSpanExample,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.layout.document_layout import PdfBackedDocumentLayoutContext
from doc_processing.layout.layout_region_types import (
    LineRegion,
    merge_line_regions,
    merge_pdf_regions,
)
from doc_processing.markdown.planning import (
    DEFAULT_BOUNDARY_PRIORITY,
    ProtectedSpan,
    build_chunk_plan,
)
from doc_processing.retrieval.parsed_statement_metadata import (
    ParsedStatementMetadata,
    ProtectedLocationAtom,
    parse_statement_metadata_from_records,
    statement_record_proof_source_offsets,
    statement_record_source_offsets,
)
from doc_processing.retrieval.region_normalization import (
    normalize_regions,
    page_indices_from_regions,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from doc_processing.statement_span_validation import STATEMENT_SPAN_MATCH_KINDS
from doc_processing.text_spans import (
    SupportsSpanBounds,
    half_open_span_line_numbers,
    line_start_offsets,
)

CHUNKER_VERSION = "3"
_BOUNDARY_PRIORITY = DEFAULT_BOUNDARY_PRIORITY
_SKIPPED_EXAMPLE_LIMIT = 10
_IntervalT = TypeVar("_IntervalT")


@dataclass(frozen=True, slots=True)
class RAGChunkBuildResult:
    """Versioned chunker snapshot, chunks, and run diagnostics."""

    chunker: RagChunkerSnapshot
    chunks: tuple[dict[str, Any], ...]
    statement_span_validation: RagStatementSpanValidationSnapshot
    location_atoms: RagLocationAtomDiagnosticsSnapshot = field(
        default_factory=RagLocationAtomDiagnosticsSnapshot.empty
    )


def _is_tex_statement_without_ocr_span(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> bool:
    """Return whether a rendered TeX statement has no canonical OCR location."""

    markdown_start_offset, markdown_end_offset = statement_record_source_offsets(
        statement
    )
    return (
        getattr(statement, "statement_text_origin", "llm") == "tex"
        and markdown_start_offset is None
        and markdown_end_offset is None
    )


def _has_ocr_location_atom(
    statement: StatementIndexRecord | RAGStatementSourceRecord,
) -> bool:
    """Return whether a row can contribute a protected OCR location atom."""

    proof_start, proof_end = statement_record_proof_source_offsets(statement)
    if proof_start is not None and proof_end is not None:
        return True
    for evidence in (statement.statement_location, statement.proof_location):
        if evidence is None:
            continue
        if any(atom.atomic_chunk_protection for atom in evidence.atoms):
            return True
    return False


def _tex_statement_chunks(
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    max_chars: int,
) -> list[dict[str, Any]]:
    """Build searchable, deliberately geometry-free chunks for TeX statements."""

    tex_records = sorted(
        (
            statement
            for statement in statement_records
            if _is_tex_statement_without_ocr_span(statement)
        ),
        key=lambda statement: statement.statement_index,
    )
    return [
        {
            "chunk_id": f"statement_tex_{statement.statement_index:06d}",
            "source_offsets": None,
            "text": statement.statement_text,
            "search_text": normalize_search_text(statement.statement_text),
            "markdown_start_offset": None,
            "markdown_end_offset": None,
            "markdown_start_line": None,
            "markdown_end_line": None,
            "page_start_index": None,
            "page_end_index": None,
            "page_indices": [],
            "pdf_regions": [],
            "line_regions": [],
            "statement_indices": [statement.statement_index],
            "math_spans": [],
            "oversized": len(statement.statement_text) > max_chars,
        }
        for statement in tex_records
    ]


def _statement_span_validation_manifest(
    statement_metadata: Sequence[ParsedStatementMetadata],
) -> RagStatementSpanValidationSnapshot:
    match_kind_counts = {kind: 0 for kind in STATEMENT_SPAN_MATCH_KINDS}
    skipped_examples: list[RagSkippedStatementSpanExample] = []

    for metadata in statement_metadata:
        match = metadata.statement_span_validation
        match_kind_counts[match.kind] += 1
        match match.kind:
            case "exact" | "compact_whitespace" | "fuzzy":
                continue
            case "partial" | "mismatch" | "invalid_offsets":
                rejected_kind = match.kind
        skipped_examples.append(
            RagSkippedStatementSpanExample(
                statement_index=metadata.index,
                name=metadata.name,
                kind=rejected_kind,
                span_length=match.span_length,
                statement_length=match.statement_length,
                reason=match.reason,
                len_ratio=(
                    round(match.len_ratio, 4) if match.len_ratio is not None else None
                ),
                char_similarity=(
                    round(match.char_similarity, 4)
                    if match.char_similarity is not None
                    else None
                ),
                token_precision=(
                    round(match.token_precision, 4)
                    if match.token_precision is not None
                    else None
                ),
                token_recall=(
                    round(match.token_recall, 4)
                    if match.token_recall is not None
                    else None
                ),
            )
        )

    skipped_examples.sort(key=lambda example: (example.statement_index, example.name))
    return RagStatementSpanValidationSnapshot(
        match_kind_counts=RagStatementSpanMatchCounts(**match_kind_counts),
        skipped_examples=tuple(skipped_examples[:_SKIPPED_EXAMPLE_LIMIT]),
    )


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


def _location_atom_diagnostics(
    atoms: Sequence[ProtectedLocationAtom],
    *,
    max_chars: int,
) -> RagLocationAtomDiagnosticsSnapshot:
    """Summarize retained atoms without widening spans or recording text."""

    size_counts = {
        "up_to_100": 0,
        "from_101_to_500": 0,
        "from_501_to_1000": 0,
        "from_1001_to_4000": 0,
        "over_4000": 0,
    }
    atoms_by_owner: dict[int, list[ProtectedLocationAtom]] = {}
    for atom in atoms:
        size = atom.span.end - atom.span.start
        if size <= 100:
            bucket = "up_to_100"
        elif size <= 500:
            bucket = "from_101_to_500"
        elif size <= 1_000:
            bucket = "from_501_to_1000"
        elif size <= 4_000:
            bucket = "from_1001_to_4000"
        else:
            bucket = "over_4000"
        size_counts[bucket] += 1
        atoms_by_owner.setdefault(atom.owner_statement_index, []).append(atom)

    protected_gap_chars_avoided = 0
    for owner_atoms in atoms_by_owner.values():
        ordered = sorted(
            ((atom.span.start, atom.span.end) for atom in owner_atoms),
        )
        if len(ordered) < 2:
            continue
        union_length = 0
        union_start, union_end = ordered[0]
        for start, end in ordered[1:]:
            if start <= union_end:
                union_end = max(union_end, end)
                continue
            union_length += union_end - union_start
            union_start, union_end = start, end
        union_length += union_end - union_start
        hull_end = max(end for _start, end in ordered)
        protected_gap_chars_avoided += hull_end - ordered[0][0] - union_length

    return RagLocationAtomDiagnosticsSnapshot(
        canonical_atom_count=sum(atom.canonical for atom in atoms),
        best_effort_atom_count=sum(not atom.canonical for atom in atoms),
        statement_atom_count=sum(atom.source_kind == "statement" for atom in atoms),
        proof_atom_count=sum(atom.source_kind == "proof" for atom in atoms),
        multi_atom_row_count=sum(
            len(owner_atoms) > 1 for owner_atoms in atoms_by_owner.values()
        ),
        oversized_contiguous_atom_count=sum(
            atom.span.end - atom.span.start > max_chars for atom in atoms
        ),
        protected_gap_chars_avoided=protected_gap_chars_avoided,
        size_distribution=RagLocationAtomSizeDistribution(**size_counts),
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
    layout_context: PdfBackedDocumentLayoutContext,
    config: RAGChunkingConfig,
) -> RAGChunkBuildResult:
    """Build one focused processing result from validated chunker inputs."""

    text = markdown_text
    chunker = RagChunkerSnapshot(version=CHUNKER_VERSION, config=config)
    tex_statement_chunks = _tex_statement_chunks(
        statement_records,
        max_chars=config.max_chars,
    )
    ocr_statement_records = [
        statement
        for statement in statement_records
        if not _is_tex_statement_without_ocr_span(statement)
        or _has_ocr_location_atom(statement)
    ]
    statement_metadata = parse_statement_metadata_from_records(
        ocr_statement_records,
        document_markdown=text,
    )
    statement_atoms = _statement_location_atoms(statement_metadata)
    location_atoms = _location_atom_diagnostics(
        statement_atoms,
        max_chars=config.max_chars,
    )
    statement_span_validation = _statement_span_validation_manifest(statement_metadata)
    if not text.strip():
        return RAGChunkBuildResult(
            chunker=chunker,
            chunks=tuple(tex_statement_chunks),
            statement_span_validation=statement_span_validation,
            location_atoms=location_atoms,
        )

    statement_protected_spans = [
        ProtectedSpan(
            atom.span.start,
            atom.span.end,
            f"{atom.source_kind}_{'canonical' if atom.canonical else 'best_effort'}",
            {
                "statement_index": atom.owner_statement_index,
                "source_kind": atom.source_kind,
                "evidence_tier": atom.evidence_tier,
                "canonical": atom.canonical,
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
    math_intervals = [
        interval
        for interval in chunk_plan.protected_spans
        if interval.kind in {"inline_math", "display_math"}
    ]
    line_starts = line_start_offsets(text)
    statement_overlaps_by_chunk = _sweep_overlaps(
        spans,
        statement_atoms,
        span_for_interval=lambda atom: atom.span,
    )
    math_overlaps_by_chunk = _sweep_overlaps(
        spans,
        math_intervals,
        span_for_interval=lambda interval: interval,
    )

    chunks: list[dict[str, Any]] = []
    for idx, (
        span,
        overlapping_statement_atoms,
        overlapping_math_intervals,
    ) in enumerate(
        zip(spans, statement_overlaps_by_chunk, math_overlaps_by_chunk, strict=True),
        start=1,
    ):
        chunk_text = text[span.start : span.end]
        markdown_start_line, markdown_end_line = half_open_span_line_numbers(
            line_starts,
            start=span.start,
            end=span.end,
        )
        overlapping_math = [interval.kind for interval in overlapping_math_intervals]
        statement_indices = sorted(
            {atom.owner_statement_index for atom in overlapping_statement_atoms}
        )
        fallback_region_groups = [
            atom.pdf_regions for atom in overlapping_statement_atoms if atom.pdf_regions
        ]
        fallback_pdf_regions = merge_pdf_regions(
            region_group for region_group in fallback_region_groups
        )
        fallback_line_regions: list[LineRegion] = merge_line_regions(
            atom.line_regions
            for atom in overlapping_statement_atoms
            if atom.line_regions
        )
        resolved_regions = layout_context.region_resolver.resolve_regions_for_span(
            span.start,
            span.end,
            fallback_text=chunk_text,
            max_block_span=max(1, len(statement_indices) or 1),
            topk=1,
            fallback_pdf_regions=fallback_pdf_regions,
            fallback_line_regions=fallback_line_regions,
        )
        pdf_regions_for_chunk = list(resolved_regions.pdf_regions)
        line_regions = list(resolved_regions.line_regions)
        pdf_region_source = resolved_regions.pdf_region_source or "ocr_block"
        pdf_regions = normalize_regions(pdf_regions_for_chunk, source=pdf_region_source)
        normalized_line_regions = normalize_regions(line_regions, source="alignment")
        page_indices = page_indices_from_regions(pdf_regions, normalized_line_regions)
        oversized = span.oversized or (span.end - span.start) > config.max_chars
        chunks.append(
            {
                "chunk_id": f"chunk_{idx:03d}",
                "source_offsets": {"start": span.start, "end": span.end},
                "text": chunk_text,
                "search_text": normalize_search_text(chunk_text),
                "markdown_start_offset": span.start,
                "markdown_end_offset": span.end,
                "markdown_start_line": markdown_start_line,
                "markdown_end_line": markdown_end_line,
                "page_start_index": page_indices[0] if page_indices else None,
                "page_end_index": page_indices[-1] if page_indices else None,
                "page_indices": page_indices,
                "pdf_regions": pdf_regions,
                "line_regions": normalized_line_regions,
                "statement_indices": statement_indices,
                "math_spans": overlapping_math,
                "oversized": oversized,
            }
        )
    chunks.extend(tex_statement_chunks)
    return RAGChunkBuildResult(
        chunker=chunker,
        chunks=tuple(chunks),
        statement_span_validation=statement_span_validation,
        location_atoms=location_atoms,
    )


def build_rag_chunks(
    text: str,
    statement_records: Sequence[StatementIndexRecord | RAGStatementSourceRecord],
    *,
    layout_context: PdfBackedDocumentLayoutContext,
    max_chars: int,
    min_chunk_chars: int = 0,
) -> list[dict[str, Any]]:
    """Build chunk payloads without the run manifest or persistence identity.

    This is the lightweight contract used by callers that do not persist a
    chunking run. Ranking is intentionally absent; database search and fallback
    ranking operate on the emitted payloads later.
    """
    config = RAGChunkingConfig(max_chars=max_chars, min_chunk_chars=min_chunk_chars)
    result = run_rag_chunking(
        markdown_text=text,
        statement_records=statement_records,
        layout_context=layout_context,
        config=config,
    )
    return list(result.chunks)
