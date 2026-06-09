from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from app.observability.contracts import LlmUsageObserver
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request
from doc_processing.llm_io.payloads import safe_provider_completion_summary

from .chunks import MarkdownChunk
from .contracts import ExtractionConfig
from .normalization import normalize_extraction_completion
from .observability import (
    StatementPipelineObserver,
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    duration_ms,
    notify_statement_observer,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], Awaitable[None] | None]
EXTRACTION_CACHE_SCHEMA_VERSION = 1


class StatementExtractionCache(Protocol):
    async def load_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> Mapping[str, dict[str, Any]]: ...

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
        payload: dict[str, Any],
    ) -> None: ...


@dataclass(slots=True, frozen=True)
class ExtractionPart:
    part_name: str
    source_chunk_id: str
    source_text: str
    source_start: int
    source_end: int
    payload: dict[str, Any]


def extraction_source_text_sha256(source_text: str) -> str:
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_extraction_run_key(
    *,
    markdown_text: str,
    chunk_limit: int,
    system_prompt: str,
    config: ExtractionConfig,
) -> str:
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
    payload: dict[str, Any],
) -> ExtractionPart:
    return ExtractionPart(
        part_name=f"{chunk.chunk_id}.json",
        source_chunk_id=chunk.chunk_id,
        source_text=chunk.source_text,
        source_start=chunk.start,
        source_end=chunk.end,
        payload=payload,
    )


def _chunk_observability_payload(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": idx,
        "chunk_total": total,
        "chunk_char_count": len(chunk.source_text),
        "source_offsets": {"start": chunk.start, "end": chunk.end},
    }


def _llm_post_provider_payload(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
    llm_call_id: str,
    model: str,
    provider: str,
    completion: dict[str, Any] | None = None,
    run_key: str | None = None,
) -> dict[str, Any]:
    payload = {
        **_chunk_observability_payload(chunk=chunk, idx=idx, total=total),
        "llm_call_id": llm_call_id,
        "model": model,
        "provider": provider,
    }
    if completion is not None:
        payload.update(safe_provider_completion_summary(completion))
    if run_key is not None:
        payload["run_key_sha256"] = hashlib.sha256(run_key.encode("utf-8")).hexdigest()
    return payload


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
) -> dict[str, Any]:
    logger.info("[%d/%d] Extracting statements from %s", idx, total, chunk.chunk_id)
    request_start = perf_counter()
    llm_call_id = f"llm_{uuid4()}"
    chunk_payload = _chunk_observability_payload(chunk=chunk, idx=idx, total=total)
    request_payload = {
        **chunk_payload,
        "llm_call_id": llm_call_id,
        "model": model,
        "provider": provider,
    }
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.LLM_CHUNK_REQUEST,
            status=StatementTelemetryStatus.STARTED,
            payload_json=request_payload,
        ),
    )
    try:
        completion = await send_llm_request(
            client,
            chunk.source_text,
            system_prompt,
            model,
            llm_call_id=llm_call_id,
            observability_metadata={"chunk": chunk_payload},
            usage_observer=usage_observer,
        )
    except Exception as exc:
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.LLM_CHUNK_REQUEST,
                status=StatementTelemetryStatus.FAILED,
                level="error",
                duration_ms=duration_ms(request_start),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json=request_payload,
            ),
        )
        raise
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.LLM_CHUNK_REQUEST,
            status=StatementTelemetryStatus.COMPLETED,
            duration_ms=duration_ms(request_start),
            payload_json={
                **request_payload,
                **safe_provider_completion_summary(completion),
            },
        ),
    )
    normalization_start = perf_counter()
    normalization_payload = _llm_post_provider_payload(
        chunk=chunk,
        idx=idx,
        total=total,
        llm_call_id=llm_call_id,
        model=model,
        provider=provider,
        completion=completion,
    )
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.LLM_CHUNK_NORMALIZATION,
            status=StatementTelemetryStatus.STARTED,
            payload_json=normalization_payload,
        ),
    )
    try:
        payload = normalize_extraction_completion(
            Path(f"{chunk.chunk_id}.md"), completion
        )
    except Exception as exc:
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.LLM_CHUNK_NORMALIZATION,
                status=StatementTelemetryStatus.FAILED,
                level="error",
                duration_ms=duration_ms(normalization_start),
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload_json=normalization_payload,
            ),
        )
        raise
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.LLM_CHUNK_NORMALIZATION,
            status=StatementTelemetryStatus.COMPLETED,
            duration_ms=duration_ms(normalization_start),
            payload_json=normalization_payload,
        ),
    )
    payload["source_file"] = f"{chunk.chunk_id}.md"
    if extraction_cache is not None and run_key is not None:
        cache_start = perf_counter()
        cache_payload = _llm_post_provider_payload(
            chunk=chunk,
            idx=idx,
            total=total,
            llm_call_id=llm_call_id,
            model=model,
            provider=provider,
            run_key=run_key,
        )
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.EXTRACTION_CACHE_WRITE,
                status=StatementTelemetryStatus.STARTED,
                payload_json=cache_payload,
            ),
        )
        try:
            await extraction_cache.store_part(
                run_key=run_key,
                chunk=chunk,
                payload=payload,
            )
        except Exception as exc:
            await notify_statement_observer(
                observer,
                StatementPipelineTelemetryRecord(
                    stage=StatementTelemetryStage.EXTRACTION_CACHE_WRITE,
                    status=StatementTelemetryStatus.FAILED,
                    level="error",
                    duration_ms=duration_ms(cache_start),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    payload_json=cache_payload,
                ),
            )
            raise
        await notify_statement_observer(
            observer,
            StatementPipelineTelemetryRecord(
                stage=StatementTelemetryStage.EXTRACTION_CACHE_WRITE,
                status=StatementTelemetryStatus.COMPLETED,
                duration_ms=duration_ms(cache_start),
                payload_json=cache_payload,
            ),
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
) -> list[ExtractionPart]:
    prompt_path = Path(config.prompt_file)
    system_prompt = load_prompt_file(prompt_path)
    run_key = build_extraction_run_key(
        markdown_text=markdown_text,
        chunk_limit=chunk_limit,
        system_prompt=system_prompt,
        config=config,
    )
    cached_payloads: Mapping[str, dict[str, Any]] = {}
    if extraction_cache is not None:
        if force_refresh:
            await extraction_cache.clear_parts(run_key=run_key, chunks=chunks)
        else:
            cached_payloads = await extraction_cache.load_parts(
                run_key=run_key,
                chunks=chunks,
            )
    cached_count = len(cached_payloads)
    await notify_statement_observer(
        observer,
        StatementPipelineTelemetryRecord(
            stage=StatementTelemetryStage.CACHE_SUMMARY,
            status=StatementTelemetryStatus.COMPLETED,
            payload_json={
                "chunk_count": len(chunks),
                "cached_chunk_count": cached_count,
                "uncached_chunk_count": max(0, len(chunks) - cached_count),
                "force_refresh": force_refresh,
                "cached_chunk_ids": sorted(cached_payloads),
            },
        ),
    )

    client = get_client(
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.custom_llm_provider,
        reasoning_effort=config.reasoning_effort,
    )
    completed = cached_count
    progress_lock = asyncio.Lock()

    async def on_result(result) -> None:
        nonlocal completed
        if progress_callback is None or not result.succeeded:
            return
        async with progress_lock:
            completed += 1
            try:
                maybe_awaitable = progress_callback(completed, len(chunks))
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            except Exception as exc:  # noqa: BLE001
                logger.exception("Statement extraction progress callback failed.")
                await _record_progress_failure(
                    observer,
                    exc=exc,
                    completed=completed,
                    total=len(chunks),
                )

    if cached_count and progress_callback is not None:
        try:
            maybe_awaitable = progress_callback(cached_count, len(chunks))
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
        except Exception as exc:  # noqa: BLE001
            logger.exception("Statement extraction progress callback failed.")
            await _record_progress_failure(
                observer,
                exc=exc,
                completed=cached_count,
                total=len(chunks),
            )

    chunks_to_extract = [
        chunk for chunk in chunks if chunk.chunk_id not in cached_payloads
    ]
    planned_chunk_indices = {
        chunk.chunk_id: position for position, chunk in enumerate(chunks, start=1)
    }

    try:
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
            ),
            concurrency=config.concurrency,
            delay_between_starts=config.delay_seconds,
            delay_after_success=config.delay_after_request,
            on_result=on_result if progress_callback is not None else None,
        )
    finally:
        await client.close()

    failures = [result for result in results if not result.succeeded]
    if failures:
        first_failure = failures[0]
        if first_failure.exception is not None:
            raise first_failure.exception
        raise RuntimeError(first_failure.error or "LLM extraction job failed")

    new_payloads_by_chunk_id: dict[str, dict[str, Any]] = {}
    for result in results:
        if result.value is None:
            raise RuntimeError("LLM extraction job returned no payload.")
        new_payloads_by_chunk_id[result.item.chunk_id] = result.value

    payloads: list[dict[str, Any]] = []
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
) -> tuple[dict[str, Any], list[ExtractionPart]]:
    if extraction_payloads is not None:
        if len(extraction_payloads) != len(chunks):
            raise ValueError(
                "Fixture extraction payload count must match markdown chunk count."
            )
        if progress_callback is not None:
            try:
                maybe_awaitable = progress_callback(len(chunks), len(chunks))
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable
            except Exception as exc:  # noqa: BLE001
                logger.exception("Statement extraction progress callback failed.")
                await _record_progress_failure(
                    observer,
                    exc=exc,
                    completed=len(chunks),
                    total=len(chunks),
                )
        return (
            {
                "provider": "fixture",
                "model": config.model,
                "prompt_file": str(config.prompt_file),
                "processed": len(extraction_payloads),
                "skipped": 0,
                "errors": 0,
            },
            [
                _extraction_part_from_payload(chunk, payload)
                for chunk, payload in zip(chunks, extraction_payloads, strict=True)
            ],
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
    )
    return (
        {
            "provider": config.provider,
            "model": config.model,
            "prompt_file": str(config.prompt_file),
            "processed": len(parts),
            "skipped": 0,
            "errors": 0,
        },
        parts,
    )
