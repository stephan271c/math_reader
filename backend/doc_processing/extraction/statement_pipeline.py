from __future__ import annotations

import asyncio
import inspect
import logging
from time import perf_counter
from typing import Any

from doc_processing.layout.bbox_index import OcrBlocksPayload
from app.observability.contracts import LlmUsageObserver

from .chunks import build_markdown_chunks
from .contracts import StatementPipelineConfig
from .extraction_runner import (
    ProgressCallback,
    StatementExtractionCache,
    _run_extraction_async,
)
from .observability import (
    StatementPipelineObserver,
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    duration_ms,
    notify_statement_observer,
)
from .region_enrichment import run_enrichment

logger = logging.getLogger(__name__)


async def run_statement_pipeline_async(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes | None = None,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
) -> dict[str, Any]:
    chunk_planning_start = perf_counter()
    try:
        chunks = build_markdown_chunks(
            markdown_text,
            limit=config.extraction_chunk_limit,
        )
    except Exception as exc:
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.CHUNKS_PLANNED,
                status=StatementTelemetryStatus.FAILED,
                level="error",
                duration_ms=duration_ms(chunk_planning_start),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={"chunk_limit": config.extraction_chunk_limit},
            ),
        )
        raise
    chunk_char_counts = [len(chunk.source_text) for chunk in chunks]
    chunking = {
        "limit": config.extraction_chunk_limit,
        "chunk_count": len(chunks),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "char_count": len(chunk.source_text),
                "source_offsets": {"start": chunk.start, "end": chunk.end},
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ],
    }
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CHUNKS_PLANNED,
            status=StatementTelemetryStatus.COMPLETED,
            payload_json={
                "chunk_count": len(chunks),
                "chunk_limit": config.extraction_chunk_limit,
                "total_chunk_chars": sum(chunk_char_counts),
                "min_chunk_chars": min(chunk_char_counts) if chunk_char_counts else 0,
                "max_chunk_chars": max(chunk_char_counts) if chunk_char_counts else 0,
                "chunk_ids": [chunk.chunk_id for chunk in chunks],
            },
        ),
    )
    if progress_callback is not None:
        try:
            maybe_awaitable = progress_callback(0, len(chunks))
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception as exc:  # noqa: BLE001
            logger.exception("Statement extraction progress callback failed.")
            await _record_progress_failure(
                observer,
                exc=exc,
                completed=0,
                total=len(chunks),
            )

    extraction_start = perf_counter()
    try:
        extraction, parts = await _run_extraction_async(
            chunks,
            config.extraction,
            markdown_text=markdown_text,
            chunk_limit=config.extraction_chunk_limit,
            extraction_payloads=extraction_payloads,
            extraction_cache=extraction_cache,
            force_refresh=force_refresh,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
        )
        resolved_statements, enrichment = run_enrichment(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
            parts=parts,
            config=config.enrichment,
        )
    except Exception as exc:
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
                status=StatementTelemetryStatus.FAILED,
                level="error",
                duration_ms=duration_ms(extraction_start),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json={"chunk_count": len(chunks)},
            ),
        )
        raise
    return {
        "chunking": chunking,
        "extraction": extraction,
        "enrichment": enrichment,
        "resolved_statements": resolved_statements,
    }


def run_statement_pipeline(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes | None = None,
    config: StatementPipelineConfig,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        run_statement_pipeline_async(
            document_id=document_id,
            markdown_text=markdown_text,
            ocr_blocks=ocr_blocks,
            source_pdf=source_pdf,
            config=config,
            extraction_payloads=extraction_payloads,
            extraction_cache=extraction_cache,
            force_refresh=force_refresh,
            progress_callback=progress_callback,
            observer=observer,
            usage_observer=usage_observer,
        )
    )


async def _record_progress_failure(
    observer: StatementPipelineObserver | None,
    *,
    exc: BaseException,
    completed: int,
    total: int,
) -> None:
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.PROGRESS,
            status=StatementTelemetryStatus.FAILED,
            level="warning",
            error_type=type(exc).__name__,
            error_message=str(exc),
            payload_json={"completed": completed, "total": total},
        ),
    )
