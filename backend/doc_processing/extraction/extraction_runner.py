"""Run chunk-level statement extraction and normalize cacheable parts.

The cache boundary stores normalized provider payloads per source chunk. It does
not store enriched statements, canonical offsets, or resolved references because
those depend on whole-document ordering and layout context.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TypedDict
from uuid import uuid4

from app.observability.contracts import JsonValue, LlmUsageObserver
from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request
from doc_processing.llm_io.payloads import extract_response_text

from .chunks import MarkdownChunk
from .contracts import ExtractionConfig, NormalizedExtractionPayload
from .normalization import (
    as_normalized_extraction_payload,
    normalize_extraction_completion,
)
from .observability import (
    StatementPipelineObserver,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    duration_ms,
    notify_statement_event,
)
from .parts import ExtractionPartPayloadError
from .progress import (
    ProgressCallback,
    is_progress_milestone,
    report_required_progress,
)

logger = logging.getLogger(__name__)

EXTRACTION_CACHE_SCHEMA_VERSION = 1


class StatementExtractionCache(Protocol):
    """Stage cache for normalized chunk-level LLM extraction payloads.

    Implementations cache ``NormalizedExtractionPayload`` parts, not final
    app-valid statement-index data. Final app validation belongs downstream
    after chunk collection, enrichment, and reference resolution.
    """

    async def load_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> Mapping[str, NormalizedExtractionPayload]: ...

    async def clear_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> None: ...

    async def store_part(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        payload: NormalizedExtractionPayload,
    ) -> None: ...


@dataclass(slots=True, frozen=True)
class ExtractionPart:
    """Normalized extraction payload plus the source chunk needed for span lookup."""

    part_name: str
    source_chunk_id: str
    source_text: str
    source_start: int
    source_end: int
    payload: NormalizedExtractionPayload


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
    """Owned normalized parts and their response-boundary summary."""

    summary: ExtractionSummary
    parts: tuple[ExtractionPart, ...]


def extraction_source_text_sha256(source_text: str) -> str:
    return sha256_hex(source_text)


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    return canonical_json_sha256(payload, ensure_ascii=False)


def build_extraction_run_key(
    *,
    markdown_text: str,
    chunk_limit: int,
    system_prompt: str,
    config: ExtractionConfig,
) -> str:
    """Hash extraction inputs that would change cached chunk payload semantics."""

    return _canonical_json_sha256(
        {
            "schema_version": EXTRACTION_CACHE_SCHEMA_VERSION,
            "ocr_markdown_sha256": extraction_source_text_sha256(markdown_text),
            "chunk_limit": chunk_limit,
            "prompt_sha256": extraction_source_text_sha256(system_prompt),
            "provider": config.provider,
            "custom_llm_provider": config.custom_llm_provider,
            "model": config.model,
            "base_url": config.base_url,
            "reasoning_effort": config.reasoning_effort,
        }
    )


def _extraction_part_from_payload(
    chunk: MarkdownChunk,
    payload: NormalizedExtractionPayload,
) -> ExtractionPart:
    return ExtractionPart(
        part_name=f"{chunk.chunk_id}.json",
        source_chunk_id=chunk.chunk_id,
        source_text=chunk.source_text,
        source_start=chunk.start,
        source_end=chunk.end,
        payload=payload,
    )


_MISSING = object()


def _payload_type_name(value: object) -> str:
    return "missing" if value is _MISSING else type(value).__name__


def _normalized_fixture_payload(
    chunk: MarkdownChunk,
    payload: Mapping[str, Any],
) -> NormalizedExtractionPayload:
    part_name = f"{chunk.chunk_id}.json"
    response = payload.get("response", _MISSING)
    if not isinstance(response, list):
        raise ExtractionPartPayloadError(
            f"Extraction part {part_name} payload['response'] must be a list; "
            f"got {_payload_type_name(response)}"
        )
    for local_idx, item in enumerate(response):
        if not isinstance(item, Mapping):
            raise ExtractionPartPayloadError(
                f"Extraction part {part_name} response[{local_idx}] "
                f"must be an object; got {type(item).__name__}"
            )
    try:
        return as_normalized_extraction_payload(payload)
    except ValueError as exc:
        raise ExtractionPartPayloadError(
            f"Extraction part {part_name} violates normalized extraction contract: {exc}"
        ) from exc


def _chunk_diagnostic_fields(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
) -> dict[str, JsonValue]:
    """Small diagnostic field set that avoids recording chunk text."""

    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": idx,
        "chunk_total": total,
        "chunk_char_count": len(chunk.source_text),
        "source_offsets": {"start": chunk.start, "end": chunk.end},
    }


def _llm_post_provider_diagnostic_fields(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
    llm_call_id: str,
    model: str,
    provider: str,
    response_char_count: int | None = None,
    run_key: str | None = None,
) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {
        **_chunk_diagnostic_fields(chunk=chunk, idx=idx, total=total),
        "llm_call_id": llm_call_id,
        "model": model,
        "provider": provider,
    }
    if response_char_count is not None:
        fields["raw_response_chars"] = response_char_count
    if run_key is not None:
        fields["run_key_sha256"] = sha256_hex(run_key)
    return fields


async def _extract_markdown_chunk(
    *,
    client: Any,
    chunk: MarkdownChunk,
    system_prompt: str,
    model: str,
    idx: int,
    total: int,
    provider: str,
    extraction_cache: StatementExtractionCache | None = None,
    run_key: str | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> NormalizedExtractionPayload:
    detailed_diagnostics = observer is not None and include_diagnostic_details
    if detailed_diagnostics:
        logger.info("[%d/%d] Extracting statements from %s", idx, total, chunk.chunk_id)
        started_at = perf_counter()
        chunk_fields = _chunk_diagnostic_fields(
            chunk=chunk,
            idx=idx,
            total=total,
        )
    else:
        started_at = None
        chunk_fields = None
    llm_call_id = f"llm_{uuid4()}"
    try:
        completion = await send_llm_request(
            client,
            chunk.source_text,
            system_prompt,
            model,
            llm_call_id=llm_call_id,
            usage_observer=usage_observer,
        )
        payload = normalize_extraction_completion(
            Path(f"{chunk.chunk_id}.md"), completion
        )
        payload["source_file"] = f"{chunk.chunk_id}.md"
        cache_persisted = False
        if extraction_cache is not None and run_key is not None:
            # This commit is the per-chunk recovery boundary. It precedes
            # enrichment, reference resolution, final storage, and diagnostics.
            await extraction_cache.store_part(
                run_key=run_key,
                chunk=chunk,
                payload=payload,
            )
            cache_persisted = True
    except Exception:
        logger.exception(
            "Statement extraction chunk failed.",
            extra={
                **(
                    chunk_fields
                    if chunk_fields is not None
                    else {
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": idx,
                        "chunk_total": total,
                    }
                ),
                "llm_call_id": llm_call_id,
                "llm_model": model,
                "llm_provider": provider,
            },
        )
        raise

    if not detailed_diagnostics:
        return payload

    assert started_at is not None
    assert chunk_fields is not None
    response_text = extract_response_text(completion)
    completed_fields = {
        **_llm_post_provider_diagnostic_fields(
            chunk=chunk,
            idx=idx,
            total=total,
            llm_call_id=llm_call_id,
            model=model,
            provider=provider,
            response_char_count=(
                len(response_text) if response_text is not None else None
            ),
            run_key=run_key if cache_persisted else None,
        ),
        "cache_persisted": cache_persisted,
    }
    try:
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.CHUNK_COMPLETED,
            status=StatementTelemetryStatus.COMPLETED,
            duration_ms=duration_ms(started_at),
            fields=completed_fields,
        )
    except Exception:
        # Diagnostics are best effort after the paid call and durable cache
        # write; a telemetry failure must not force that chunk to run again.
        logger.warning(
            "Failed to record completed statement extraction chunk telemetry.",
            exc_info=True,
            extra={
                **chunk_fields,
                "llm_call_id": llm_call_id,
            },
        )
    return payload


async def _run_llm_extraction(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    markdown_text: str,
    chunk_limit: int,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> list[ExtractionPart]:
    prompt_path = Path(config.prompt_file)
    system_prompt = load_prompt_file(prompt_path)
    run_key = build_extraction_run_key(
        markdown_text=markdown_text,
        chunk_limit=chunk_limit,
        system_prompt=system_prompt,
        config=config,
    )
    cached_payloads: Mapping[str, NormalizedExtractionPayload] = {}
    if extraction_cache is not None:
        if force_refresh:
            await extraction_cache.clear_parts(run_key=run_key, chunks=chunks)
        else:
            cached_payloads = await extraction_cache.load_parts(
                run_key=run_key,
                chunks=chunks,
            )
    cached_count = len(cached_payloads)
    if observer is not None:
        cache_fields: dict[str, JsonValue] = {
            "chunk_count": len(chunks),
            "cached_chunk_count": cached_count,
            "uncached_chunk_count": max(0, len(chunks) - cached_count),
            "force_refresh": force_refresh,
        }
        if include_diagnostic_details:
            cached_chunk_ids: list[JsonValue] = []
            cached_chunk_ids.extend(sorted(cached_payloads))
            cache_fields["cached_chunk_ids"] = cached_chunk_ids
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.CACHE_SUMMARY,
            status=StatementTelemetryStatus.COMPLETED,
            fields=cache_fields,
        )

    client = get_client(
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.custom_llm_provider,
        reasoning_effort=config.reasoning_effort,
    )
    completed = cached_count
    last_reported = 0
    progress_failed = False
    progress_lock = asyncio.Lock()

    async def report_chunk_progress(result) -> None:
        nonlocal completed, last_reported, progress_failed
        if progress_callback is None or not result.succeeded:
            return
        async with progress_lock:
            if progress_failed:
                return
            completed += 1
            if not is_progress_milestone(
                last_reported=last_reported,
                completed=completed,
                total=len(chunks),
            ):
                return
            try:
                await report_required_progress(
                    progress_callback=progress_callback,
                    observer=observer,
                    completed=completed,
                    total=len(chunks),
                )
                last_reported = completed
            except Exception:
                progress_failed = True
                raise

    try:
        if (
            cached_count
            and progress_callback is not None
            and is_progress_milestone(
                last_reported=last_reported,
                completed=cached_count,
                total=len(chunks),
            )
        ):
            await report_required_progress(
                progress_callback=progress_callback,
                observer=observer,
                completed=cached_count,
                total=len(chunks),
            )
            last_reported = cached_count

        chunks_to_extract = [
            chunk for chunk in chunks if chunk.chunk_id not in cached_payloads
        ]
        planned_chunk_indices = {
            chunk.chunk_id: position for position, chunk in enumerate(chunks, start=1)
        }
        results = await run_llm_jobs(
            chunks_to_extract,
            lambda chunk, _idx, _total: _extract_markdown_chunk(
                client=client,
                chunk=chunk,
                system_prompt=system_prompt,
                model=config.model,
                idx=planned_chunk_indices[chunk.chunk_id],
                total=len(chunks),
                provider=config.custom_llm_provider,
                extraction_cache=extraction_cache,
                run_key=run_key,
                observer=observer,
                usage_observer=usage_observer,
                include_diagnostic_details=include_diagnostic_details,
            ),
            concurrency=config.concurrency,
            delay_between_starts=config.delay_seconds,
            delay_after_success=config.delay_after_request,
            required_on_result=(
                report_chunk_progress if progress_callback is not None else None
            ),
        )
    finally:
        await client.close()

    failures = [result for result in results if not result.succeeded]
    if failures:
        first_failure = failures[0]
        if first_failure.exception is not None:
            raise first_failure.exception
        raise RuntimeError(first_failure.error or "LLM extraction job failed")

    new_payloads_by_chunk_id: dict[str, NormalizedExtractionPayload] = {}
    for result in results:
        if result.value is None:
            raise RuntimeError("LLM extraction job returned no payload.")
        new_payloads_by_chunk_id[result.item.chunk_id] = result.value

    payloads: list[NormalizedExtractionPayload] = []
    for chunk in chunks:
        payload = cached_payloads.get(chunk.chunk_id)
        if payload is None:
            payload = new_payloads_by_chunk_id.get(chunk.chunk_id)
        if payload is None:
            raise RuntimeError(
                f"LLM extraction job returned no payload for {chunk.chunk_id}."
            )
        payloads.append(payload)
    return [
        _extraction_part_from_payload(chunk, payload)
        for chunk, payload in zip(chunks, payloads, strict=True)
    ]


async def _run_extraction_async(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    markdown_text: str,
    chunk_limit: int,
    extraction_payloads: list[dict[str, Any]] | None = None,
    extraction_cache: StatementExtractionCache | None = None,
    force_refresh: bool = False,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> ExtractionStageResult:
    if extraction_payloads is not None:
        if len(extraction_payloads) != len(chunks):
            raise ValueError(
                "Fixture extraction payload count must match markdown chunk count."
            )
        if progress_callback is not None:
            await report_required_progress(
                progress_callback=progress_callback,
                observer=observer,
                completed=len(chunks),
                total=len(chunks),
            )
        normalized_payloads = [
            _normalized_fixture_payload(chunk, payload)
            for chunk, payload in zip(chunks, extraction_payloads, strict=True)
        ]
        return ExtractionStageResult(
            summary={
                "provider": "fixture",
                "model": config.model,
                "prompt_file": str(config.prompt_file),
                "processed": len(extraction_payloads),
                "skipped": 0,
                "errors": 0,
            },
            parts=tuple(
                _extraction_part_from_payload(chunk, payload)
                for chunk, payload in zip(chunks, normalized_payloads, strict=True)
            ),
        )

    provider = config.provider.strip().lower()
    if provider not in {"llm", "litellm", "openrouter"}:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    parts = await _run_llm_extraction(
        chunks,
        config,
        markdown_text=markdown_text,
        chunk_limit=chunk_limit,
        extraction_cache=extraction_cache,
        force_refresh=force_refresh,
        progress_callback=progress_callback,
        observer=observer,
        usage_observer=usage_observer,
        include_diagnostic_details=include_diagnostic_details,
    )
    return ExtractionStageResult(
        summary={
            "provider": config.provider,
            "model": config.model,
            "prompt_file": str(config.prompt_file),
            "processed": len(parts),
            "skipped": 0,
            "errors": 0,
        },
        parts=tuple(parts),
    )
