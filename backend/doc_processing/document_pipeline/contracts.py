from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from doc_processing.llm_io.litellm_client import DEFAULT_CONCURRENCY, DEFAULT_DELAY_AFTER_REQUEST, DEFAULT_DELAY_SECONDS
from project_paths import ARTIFACTS_ROOT, PROMPTS_ROOT
from doc_processing.research_pipeline.s03_ocr_prep.split_ocr_markdown import DEFAULT_CHUNK_LIMIT
from doc_processing.research_pipeline.s04_llm_inference.run_llm_inference import DEFAULT_MODEL


@dataclass(slots=True)
class OCRConfig:
    command: list[str] = field(default_factory=list)


@dataclass(slots=True)
class IngestionConfig:
    ocr: OCRConfig = field(default_factory=OCRConfig)


@dataclass(slots=True)
class ExtractionConfig:
    provider: str = "llm"
    model: str = DEFAULT_MODEL
    prompt_file: Path = PROMPTS_ROOT / "extract_statements.md"
    concurrency: int = DEFAULT_CONCURRENCY
    delay_seconds: float = DEFAULT_DELAY_SECONDS
    delay_after_request: float = DEFAULT_DELAY_AFTER_REQUEST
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
    extraction_chunk_limit: int = DEFAULT_CHUNK_LIMIT
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    enrichment: EnrichmentConfig = field(default_factory=EnrichmentConfig)


@dataclass(slots=True)
class RAGChunkingConfig:
    model: str = DEFAULT_MODEL
    max_chars: int = 4_000
    min_chunk_chars: int = 1_000


@dataclass(slots=True)
class DocumentPipelineConfig:
    root_dir: Path = ARTIFACTS_ROOT
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    statements: StatementPipelineConfig = field(default_factory=StatementPipelineConfig)
    rag: RAGChunkingConfig | None = None
