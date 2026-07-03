"""Pipeline-owned payload contracts for statement extraction.

These shapes are the handoff between chunk-level LLM output, enrichment, and
app ingestion. Statement identity becomes canonical only after flattening; proof
text and references remain separate fields so later stages can resolve their
own spans and reference targets without reparsing the statement body.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion
from project_paths import PROMPTS_ROOT

# ── Pipeline-specific defaults (owned here, not imported) ──────────────
_DEFAULT_MODEL = "GLM-5"
_DEFAULT_CHUNK_LIMIT = 30_000
_DEFAULT_CONCURRENCY = 3
_DEFAULT_DELAY_SECONDS = 15.0
_DEFAULT_DELAY_AFTER_REQUEST = 5.0

ReferenceKind = Literal["absolute", "relative", "semantic"]


class ExtractedReferencePayload(TypedDict):
    """Reference mention emitted by extraction before target resolution."""

    raw: str
    kind: ReferenceKind
    citation: str | None
    target: str | None


class ExtractedStatementPayload(TypedDict):
    """Chunk-local statement payload accepted from LLM output and fixtures."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[ExtractedReferencePayload]


class FlattenedStatementPayload(ExtractedStatementPayload):
    """Pipeline statement after assigning a document-order identity."""

    index: int
    part_file: str
    part_statement_index: int


class EnrichedStatementPayload(ExtractedStatementPayload, total=False):
    """Resolved statement payload with optional canonical markdown/PDF locations."""

    index: int
    used_by: list[dict[str, object]]
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[PdfRegion]
    line_regions: list[LineRegion]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[PdfRegion]
    proof_line_regions: list[LineRegion]


class NormalizedExtractionPayload(TypedDict):
    """Cached per-chunk provider output after normalization and validation."""

    source_file: str
    model: str
    usage: dict[str, object]
    finish_reason: str | None
    reasoning: list[object]
    raw_response_chars: int
    response: list[ExtractedStatementPayload]


@dataclass(slots=True)
class ExtractionConfig:
    provider: str = "llm"
    model: str = _DEFAULT_MODEL
    api_key: str | None = None
    base_url: str | None = None
    custom_llm_provider: str = "openai"
    reasoning_effort: str | None = None
    prompt_file: Path = PROMPTS_ROOT / "extract_statements.md"
    concurrency: int = _DEFAULT_CONCURRENCY
    delay_seconds: float = _DEFAULT_DELAY_SECONDS
    delay_after_request: float = _DEFAULT_DELAY_AFTER_REQUEST
    skip_existing: bool = True


@dataclass(slots=True)
class EnrichmentConfig:
    link_equation_bboxes: bool = True
    bbox_near_window: int = 40
    bbox_global_fallback: bool = True
    bbox_anchor_topk: int = 3
    highlight_window_topk: int = 1
    highlight_max_block_span: int = 6


@dataclass(slots=True)
class StatementPipelineConfig:
    extraction_chunk_limit: int = _DEFAULT_CHUNK_LIMIT
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    enrichment: EnrichmentConfig = field(default_factory=EnrichmentConfig)
