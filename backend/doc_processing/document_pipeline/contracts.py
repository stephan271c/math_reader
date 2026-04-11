from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from project_paths import PROMPTS_ROOT

# ── Pipeline-specific defaults (owned here, not imported) ──────────────
_DEFAULT_MODEL = "GLM-5"
_DEFAULT_CHUNK_LIMIT = 30_000
_DEFAULT_CONCURRENCY = 3
_DEFAULT_DELAY_SECONDS = 15.0
_DEFAULT_DELAY_AFTER_REQUEST = 5.0


@dataclass(slots=True)
class ExtractionConfig:
    provider: str = "llm"
    model: str = _DEFAULT_MODEL
    api_key: str | None = None
    base_url: str | None = None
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


@dataclass(slots=True)
class RAGChunkingConfig:
    model: str = _DEFAULT_MODEL
    max_chars: int = 4_000
    min_chunk_chars: int = 1_000
