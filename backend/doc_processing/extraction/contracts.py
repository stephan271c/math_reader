"""Pipeline-owned payload contracts for statement extraction.

These shapes are the handoff between chunk-level LLM output, enrichment, and
app ingestion. Statement identity becomes canonical only after flattening; proof
text and references remain separate fields so later stages can resolve their
own spans and reference targets without reparsing the statement body.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from doc_processing.llm_io.api_protocol import ApiProtocol
from doc_processing.llm_io.reasoning import ReasoningControlKind

# ── Pipeline-specific defaults (owned here, not imported) ──────────────
_DEFAULT_MODEL = "GLM-5"
_DEFAULT_CHUNK_LIMIT = 30_000
_DEFAULT_CONCURRENCY = 3
_DEFAULT_DELAY_SECONDS = 15.0
_DEFAULT_SUCCESS_COOLDOWN_SECONDS = 5.0
DEFAULT_EXTRACTION_PROMPT_FILE = (
    Path(__file__).resolve().parents[1] / "prompts" / "extract_statements.md"
)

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


class NormalizedExtractionPayload(TypedDict):
    """Cached per-chunk provider output after normalization and validation."""

    source_file: str
    model: str
    api_protocol: NotRequired[ApiProtocol]
    usage: dict[str, object]
    finish_reason: str | None
    reasoning: list[object]
    raw_response_chars: int
    response: list[ExtractedStatementPayload]


@dataclass(slots=True, frozen=True)
class ExtractionPart:
    """Normalized extraction payload plus its source chunk context."""

    part_name: str
    source_chunk_id: str
    source_text: str
    source_start: int
    source_end: int
    payload: NormalizedExtractionPayload
    source_metadata: dict[str, Any] = field(default_factory=dict)


class ExtractionSummary(TypedDict):
    """Bounded response and telemetry summary for one extraction stage."""

    provider: str
    model: str
    prompt_file: str
    processed: int
    skipped: int
    errors: int


@dataclass(slots=True, frozen=True)
class ExtractionStageResult:
    """Typed handoff from live extraction to deterministic processing."""

    summary: ExtractionSummary
    parts: tuple[ExtractionPart, ...]


@dataclass(slots=True)
class ExtractionConfig:
    """Live extraction settings.

    ``api_key`` may be absent for a complete cache replay. Any cache miss
    requires a credential before provider work can be scheduled.
    """

    provider: str = "llm"
    model: str = _DEFAULT_MODEL
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    custom_llm_provider: str = "openai"
    api_protocol: ApiProtocol = "chat_completions"
    adapter_family: str | None = None
    timeout_seconds: float = 1200.0
    retries_after_initial: int = 0
    reasoning_effort: str | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    thinking_enabled: bool = False
    prompt_file: Path = DEFAULT_EXTRACTION_PROMPT_FILE
    concurrency: int = _DEFAULT_CONCURRENCY
    delay_seconds: float = _DEFAULT_DELAY_SECONDS
    success_cooldown_seconds: float = _DEFAULT_SUCCESS_COOLDOWN_SECONDS


@dataclass(slots=True)
class EnrichmentConfig:
    link_equation_bboxes: bool = True
    bbox_block_radius: int = 40
    bbox_global_fallback: bool = True
    bbox_anchor_topk: int = 3
    highlight_window_topk: int = 1
    highlight_max_block_span: int = 6


@dataclass(slots=True)
class StatementPipelineConfig:
    extraction_chunk_limit: int = _DEFAULT_CHUNK_LIMIT
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    enrichment: EnrichmentConfig = field(default_factory=EnrichmentConfig)
