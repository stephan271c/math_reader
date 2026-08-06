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
from typing import Any, Protocol
from uuid import uuid4

from app.observability.contracts import JsonValue, LlmUsageObserver
from core.digests import canonical_json_sha256, sha256_hex
from doc_processing.llm_io.client_config import get_client
from doc_processing.llm_io.jobs import load_prompt_file, run_llm_jobs
from doc_processing.llm_io.litellm_client import send_llm_request

from .chunks import MarkdownChunk
from .contracts import (
    ExtractionConfig,
    ExtractionPart,
    ExtractionStageResult,
    NormalizedExtractionPayload,
)
from .normalization import (
    ExtractionOutputContractError,
    ExtractionOutputFailureReason,
    NormalizedExtractionAttempt,
    classify_extraction_completion,
)
from .observability import (
    StatementPipelineObserver,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    duration_ms,
    notify_statement_event,
)
from .progress import (
    ProgressCallback,
    is_progress_milestone,
    report_required_progress,
)

logger = logging.getLogger(__name__)

EXTRACTION_CACHE_SCHEMA_VERSION = 3
OUTPUT_ATTEMPT_MAX = 2

_OUTPUT_CORRECTIONS = {
    ExtractionOutputFailureReason.NO_CONTENT: (
        "The prior response was empty. Return only the complete required JSON array."
    ),
    ExtractionOutputFailureReason.MALFORMED_JSON: (
        "The prior response was not one complete JSON document. Return only the "
        "complete required JSON array."
    ),
    ExtractionOutputFailureReason.INCOMPLETE_FINISH_REASON: (
        "The prior response was incomplete. Return only the complete required JSON "
        "array."
    ),
    ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL: (
        "The prior response used the wrong top-level JSON type. Return only the "
        "required JSON array."
    ),
    ExtractionOutputFailureReason.UNSUPPORTED_RESPONSE_ENVELOPE: (
        "The prior response used an unsupported JSON object wrapper. Return only "
        "the required JSON array."
    ),
    ExtractionOutputFailureReason.SINGLETON_REQUIRES_RETRY: (
        "The prior response returned one bare object. Return the complete required "
        "JSON array, including every statement in the source."
    ),
    ExtractionOutputFailureReason.INVALID_CANDIDATES: (
        "The prior response omitted or invalidated required statement fields. Return "
        "only the complete required JSON array with every required field."
    ),
}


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

    async def store_part(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        payload: NormalizedExtractionPayload,
    ) -> None: ...


@dataclass(slots=True, frozen=True)
class ExtractionCacheContext:
    """Complete cache-write capability for one extraction run."""

    cache: StatementExtractionCache
    run_key: str

    def __post_init__(self) -> None:
        if self.cache is None:
            raise ValueError("Extraction cache context requires a cache.")
        if not self.run_key:
            raise ValueError("Extraction cache context requires a run key.")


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
            "ocr_markdown_sha256": sha256_hex(markdown_text),
            "chunk_limit": chunk_limit,
            "prompt_sha256": sha256_hex(system_prompt),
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
        source_metadata=dict(chunk.metadata),
    )


def _chunk_identity_diagnostic_fields(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
) -> dict[str, JsonValue]:
    return {
        "chunk_id": chunk.chunk_id,
        "chunk_index": idx,
        "chunk_total": total,
    }


def _chunk_diagnostic_fields(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
) -> dict[str, JsonValue]:
    """Verbose chunk fields that avoid recording chunk text."""

    return {
        **_chunk_identity_diagnostic_fields(chunk=chunk, idx=idx, total=total),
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
) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {
        **_chunk_diagnostic_fields(chunk=chunk, idx=idx, total=total),
        "llm_call_id": llm_call_id,
        "model": model,
        "provider": provider,
    }
    if response_char_count is not None:
        fields["raw_response_chars"] = response_char_count
    return fields


def _corrective_system_prompt(
    system_prompt: str,
    reason: ExtractionOutputFailureReason,
) -> str:
    return f"{system_prompt}\n\nOutput correction: {_OUTPUT_CORRECTIONS[reason]}"


def _output_attempt_diagnostic_fields(
    *,
    chunk: MarkdownChunk,
    idx: int,
    total: int,
    output_attempt: int,
    llm_call_id: str,
    model: str,
    provider: str,
    classification: str,
    finish_reason: str | None,
    raw_response_chars: int | None,
    parse_provenance: str | None,
    parsed_top_level_type: str | None,
    raw_candidate_count: int | None,
    admitted_candidate_count: int | None,
    repaired_optional_candidate_count: int | None,
    cache_persisted: bool,
    include_verbose_details: bool,
) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {
        **_chunk_identity_diagnostic_fields(chunk=chunk, idx=idx, total=total),
        "output_attempt": output_attempt,
        "output_attempt_max": OUTPUT_ATTEMPT_MAX,
        "llm_call_id": llm_call_id,
        "model": model,
        "provider": provider,
        "output_classification": classification,
        "finish_reason": finish_reason,
        "raw_response_chars": raw_response_chars,
        "parse_provenance": parse_provenance or "none",
        "parsed_top_level_type": parsed_top_level_type,
        "raw_candidate_count": raw_candidate_count,
        "admitted_candidate_count": admitted_candidate_count,
        "repaired_optional_candidate_count": repaired_optional_candidate_count,
        "cache_persisted": cache_persisted,
    }
    if include_verbose_details:
        fields.update(
            {
                "chunk_char_count": len(chunk.source_text),
                "source_offsets": {"start": chunk.start, "end": chunk.end},
            }
        )
    return fields


async def _notify_output_attempt(
    observer: StatementPipelineObserver | None,
    *,
    status: StatementTelemetryStatus,
    fields: dict[str, JsonValue],
) -> None:
    try:
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.OUTPUT_ATTEMPT,
            status=status,
            level=("warning" if status is StatementTelemetryStatus.FAILED else "info"),
            fields=fields,
        )
    except Exception:
        logger.warning(
            "Failed to record statement extraction output-attempt telemetry.",
            exc_info=True,
            extra={
                "chunk_id": fields["chunk_id"],
                "output_attempt": fields["output_attempt"],
                "llm_call_id": fields["llm_call_id"],
            },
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
    cache_context: ExtractionCacheContext | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> NormalizedExtractionPayload:
    diagnostics_enabled = observer is not None
    verbose_diagnostics = diagnostics_enabled and include_diagnostic_details
    if verbose_diagnostics:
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
    llm_call_id: str | None = None
    normalized_attempt: NormalizedExtractionAttempt | None = None
    output_attempt = 0
    retry_reason: ExtractionOutputFailureReason | None = None
    try:
        for output_attempt in range(1, OUTPUT_ATTEMPT_MAX + 1):
            llm_call_id = f"llm_{uuid4()}"
            attempt_system_prompt = (
                system_prompt
                if retry_reason is None
                else _corrective_system_prompt(system_prompt, retry_reason)
            )
            completion = await send_llm_request(
                client,
                chunk.source_text,
                attempt_system_prompt,
                model,
                llm_call_id=llm_call_id,
                usage_observer=usage_observer,
            )
            try:
                normalized_attempt = classify_extraction_completion(
                    Path(f"{chunk.chunk_id}.md"),
                    completion,
                    allow_singleton=output_attempt == OUTPUT_ATTEMPT_MAX,
                )
            except ExtractionOutputContractError as exc:
                if diagnostics_enabled:
                    await _notify_output_attempt(
                        observer,
                        status=StatementTelemetryStatus.FAILED,
                        fields=_output_attempt_diagnostic_fields(
                            chunk=chunk,
                            idx=idx,
                            total=total,
                            output_attempt=output_attempt,
                            llm_call_id=llm_call_id,
                            model=model,
                            provider=provider,
                            classification=exc.reason.value,
                            finish_reason=exc.finish_reason,
                            raw_response_chars=exc.raw_response_chars,
                            parse_provenance=(
                                exc.parse_provenance.value
                                if exc.parse_provenance is not None
                                else None
                            ),
                            parsed_top_level_type=exc.parsed_top_level_type,
                            raw_candidate_count=exc.raw_candidate_count,
                            admitted_candidate_count=(exc.admitted_candidate_count),
                            repaired_optional_candidate_count=(
                                exc.repaired_optional_candidate_count
                            ),
                            cache_persisted=False,
                            include_verbose_details=include_diagnostic_details,
                        ),
                    )
                if output_attempt == OUTPUT_ATTEMPT_MAX:
                    raise
                retry_reason = exc.reason
                continue
            break

        if normalized_attempt is None:
            raise RuntimeError(
                "Statement extraction output attempts produced no result."
            )

        payload = normalized_attempt.payload
        payload["source_file"] = f"{chunk.chunk_id}.md"
        cache_persisted = False
        try:
            if cache_context is not None:
                # This commit is the per-chunk recovery boundary. It precedes
                # enrichment, reference resolution, final storage, and diagnostics.
                await cache_context.cache.store_part(
                    run_key=cache_context.run_key,
                    chunk=chunk,
                    payload=payload,
                )
                cache_persisted = True
        finally:
            if diagnostics_enabled:
                assert llm_call_id is not None
                await _notify_output_attempt(
                    observer,
                    status=StatementTelemetryStatus.COMPLETED,
                    fields=_output_attempt_diagnostic_fields(
                        chunk=chunk,
                        idx=idx,
                        total=total,
                        output_attempt=output_attempt,
                        llm_call_id=llm_call_id,
                        model=model,
                        provider=provider,
                        classification="accepted",
                        finish_reason=payload["finish_reason"],
                        raw_response_chars=payload["raw_response_chars"],
                        parse_provenance=(normalized_attempt.parse_provenance.value),
                        parsed_top_level_type=(
                            normalized_attempt.parsed_top_level_type
                        ),
                        raw_candidate_count=(normalized_attempt.raw_candidate_count),
                        admitted_candidate_count=(
                            normalized_attempt.admitted_candidate_count
                        ),
                        repaired_optional_candidate_count=(
                            normalized_attempt.repaired_optional_candidate_count
                        ),
                        cache_persisted=cache_persisted,
                        include_verbose_details=include_diagnostic_details,
                    ),
                )
    except Exception:
        logger.exception(
            "Statement extraction chunk failed.",
            extra={
                **(
                    chunk_fields
                    if chunk_fields is not None
                    else _chunk_identity_diagnostic_fields(
                        chunk=chunk,
                        idx=idx,
                        total=total,
                    )
                ),
                "llm_call_id": llm_call_id,
                "llm_model": model,
                "llm_provider": provider,
            },
        )
        raise

    if not verbose_diagnostics:
        return payload

    assert started_at is not None
    assert chunk_fields is not None
    assert llm_call_id is not None
    completed_fields = {
        **_llm_post_provider_diagnostic_fields(
            chunk=chunk,
            idx=idx,
            total=total,
            llm_call_id=llm_call_id,
            model=model,
            provider=provider,
            response_char_count=payload["raw_response_chars"],
        ),
        "output_attempt": output_attempt,
        "output_attempt_max": OUTPUT_ATTEMPT_MAX,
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
    system_prompt: str,
    cached_payloads: Mapping[str, NormalizedExtractionPayload],
    cache_context: ExtractionCacheContext | None = None,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> list[ExtractionPart]:
    cached_count = len(cached_payloads)
    if observer is not None:
        cache_fields: dict[str, JsonValue] = {
            "chunk_count": len(chunks),
            "cached_chunk_count": cached_count,
            "uncached_chunk_count": max(0, len(chunks) - cached_count),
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
    if not chunks_to_extract:
        return [
            _extraction_part_from_payload(chunk, cached_payloads[chunk.chunk_id])
            for chunk in chunks
        ]

    client = get_client(
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.custom_llm_provider,
        reasoning_effort=config.reasoning_effort,
    )
    try:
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
                cache_context=cache_context,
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


async def run_live_extraction_async(
    chunks: list[MarkdownChunk],
    config: ExtractionConfig,
    *,
    markdown_text: str,
    chunk_limit: int,
    extraction_cache: StatementExtractionCache | None = None,
    progress_callback: ProgressCallback | None = None,
    observer: StatementPipelineObserver | None = None,
    usage_observer: LlmUsageObserver | None = None,
    include_diagnostic_details: bool = True,
) -> ExtractionStageResult:
    """Run live provider extraction, allowing credential-free full cache replay."""

    provider = config.provider.strip().lower()
    if provider not in {"llm", "litellm", "openrouter"}:
        raise ValueError(f"Unsupported extraction provider: {config.provider}")

    system_prompt = load_prompt_file(Path(config.prompt_file))
    cached_payloads: Mapping[str, NormalizedExtractionPayload] = {}
    cache_context: ExtractionCacheContext | None = None
    if extraction_cache is not None:
        run_key = build_extraction_run_key(
            markdown_text=markdown_text,
            chunk_limit=chunk_limit,
            system_prompt=system_prompt,
            config=config,
        )
        cache_context = ExtractionCacheContext(
            cache=extraction_cache,
            run_key=run_key,
        )
        cached_payloads = await extraction_cache.load_parts(
            run_key=run_key,
            chunks=chunks,
        )

    parts = await _run_llm_extraction(
        chunks,
        config,
        system_prompt=system_prompt,
        cached_payloads=cached_payloads,
        cache_context=cache_context,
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


__all__ = [
    "ExtractionCacheContext",
    "StatementExtractionCache",
    "build_extraction_run_key",
    "run_live_extraction_async",
]
