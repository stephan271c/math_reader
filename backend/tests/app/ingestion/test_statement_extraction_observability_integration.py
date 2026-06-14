from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.statement_observability import StatementPipelineTelemetryAdapter
from app.ingestion.statements import StatementExtractionService
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.observability import StatementPipelineTelemetryRecord
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    blocks: object,
    source_pdf: bytes = b"%PDF-1.4 fake",
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def _seed_document_without_artifact(
    session_factory,
    *,
    document_id,
) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                content_type="application/pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        await session.commit()


async def _statement_observability_events(
    session_factory,
    document_id,
) -> list[ObservabilityEvent]:
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
                    ObservabilityEvent.pipeline_phase == "statement_extraction",
                )
            )
        ).all()


async def _llm_usage_events(session_factory, document_id) -> list[LlmUsageEvent]:
    async with session_factory() as session:
        return (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.document_id == document_id)
            )
        ).all()


async def _statement_index_rows(
    session_factory,
    document_id,
) -> list[DocumentStatement]:
    async with session_factory() as session:
        return (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()


def _chunk_events(events: list[ObservabilityEvent]) -> list[ObservabilityEvent]:
    return [
        event
        for event in events
        if event.event_type.startswith(
            "document_pipeline.statement_extraction.llm_chunk_request."
        )
    ]


def _single_event(
    events: list[ObservabilityEvent],
    event_type: str,
) -> ObservabilityEvent:
    matches = [event for event in events if event.event_type == event_type]
    assert len(matches) == 1
    return matches[0]


def _single_terminal_chunk_event(
    events: list[ObservabilityEvent],
) -> ObservabilityEvent:
    terminal_events = [
        event
        for event in _chunk_events(events)
        if event.status in {"completed", "failed"}
    ]
    assert len(terminal_events) == 1
    assert len({event.payload_json["llm_call_id"] for event in terminal_events}) == 1
    return terminal_events[0]


def _persisted_payload_text(
    *,
    usage_events: list[LlmUsageEvent],
    stage_events: list[ObservabilityEvent],
) -> str:
    values = []
    for usage_event in usage_events:
        values.extend(
            [
                usage_event.raw_usage_json,
                usage_event.raw_response_metadata_json,
                usage_event.observability_metadata_json,
                usage_event.error_message,
            ]
        )
    values.extend(event.payload_json for event in stage_events)
    values.extend(event.error_message for event in stage_events)
    return " ".join(str(value) for value in values)


async def test_statement_extraction_service_records_internal_observability_events(
    session_factory,
) -> None:
    document_id = uuid4()
    statement_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=f"# Doc\n\n{statement_text}",
        blocks=canonical_ocr_payload(statement_text, index=1),
    )

    payload = {
        "response": [
            {
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "inferred": False,
                "statement": statement_text,
                "proof": None,
                "references": [],
                "equations": [],
            }
        ]
    }
    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(extraction_chunk_limit=1000),
        extraction_payloads=[payload],
    )

    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in by_type
    assert "document_pipeline.statement_extraction.source_ocr.started" in by_type
    assert "document_pipeline.statement_extraction.chunks_planned.completed" in by_type
    assert "document_pipeline.statement_extraction.progress.updated" in by_type
    assert (
        "document_pipeline.statement_extraction.resolved_statements.stored" in by_type
    )
    assert (
        "document_pipeline.statement_extraction.resolved_statements.started" in by_type
    )

    source_started = by_type[
        "document_pipeline.statement_extraction.source_ocr.started"
    ]
    assert source_started.payload_json["stage"] == "source_ocr"
    assert source_started.payload_json["status"] == "started"
    source_event = by_type["document_pipeline.statement_extraction.source_ocr.loaded"]
    assert source_event.payload_json["markdown_char_count"] == len(
        f"# Doc\n\n{statement_text}"
    )
    assert source_event.payload_json["block_count"] == 1

    chunks_event = by_type[
        "document_pipeline.statement_extraction.chunks_planned.completed"
    ]
    assert chunks_event.payload_json["chunk_count"] == 1
    assert chunks_event.payload_json["chunk_ids"] == ["chunk_001"]
    assert "statement" not in chunks_event.payload_json

    progress_event = by_type["document_pipeline.statement_extraction.progress.updated"]
    assert progress_event.payload_json["completed"] == 1
    assert progress_event.payload_json["total"] == 1

    stored_event = by_type[
        "document_pipeline.statement_extraction.resolved_statements.stored"
    ]
    assert stored_event.payload_json["statement_count"] == 1
    resolved_started = by_type[
        "document_pipeline.statement_extraction.resolved_statements.started"
    ]
    assert resolved_started.payload_json["stage"] == "resolved_statements"
    assert resolved_started.payload_json["status"] == "started"


async def test_statement_extraction_service_records_joinable_chunk_usage(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )

    async def fake_acompletion(**kwargs):
        class _Completion:
            def model_dump(self) -> dict:
                return {
                    "id": "completion-id",
                    "model": "provider/model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"response": []}'},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 6,
                        "total_tokens": 16,
                    },
                }

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(
            extraction_chunk_limit=1000,
            extraction=ExtractionConfig(
                api_key="api-key-should-not-persist",
                base_url="https://example.test",
                custom_llm_provider="openrouter",
                model="provider/model",
                concurrency=1,
                delay_seconds=0,
                delay_after_request=0,
            ),
        ),
    )

    usage_event = (await _llm_usage_events(session_factory, document_id))[0]
    stage_events = await _statement_observability_events(session_factory, document_id)

    chunk_events = _chunk_events(stage_events)
    assert {event.status for event in chunk_events} == {"started", "completed"}
    terminal_event = _single_terminal_chunk_event(stage_events)
    assert terminal_event.status == "completed"
    chunk_call_ids = {event.payload_json["llm_call_id"] for event in chunk_events}
    assert chunk_call_ids == {usage_event.llm_call_id}
    normalization_completed = _single_event(
        stage_events,
        "document_pipeline.statement_extraction.llm_chunk_normalization.completed",
    )
    cache_completed = _single_event(
        stage_events,
        "document_pipeline.statement_extraction.extraction_cache_write.completed",
    )
    assert normalization_completed.payload_json["chunk_id"] == "chunk_001"
    assert cache_completed.payload_json["chunk_id"] == "chunk_001"
    assert (
        normalization_completed.payload_json["llm_call_id"] == usage_event.llm_call_id
    )
    assert cache_completed.payload_json["llm_call_id"] == usage_event.llm_call_id
    assert "run_key_sha256" in cache_completed.payload_json
    assert usage_event.observability_metadata_json == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": len(source_text),
            "source_offsets": {"start": 0, "end": len(source_text)},
        }
    }
    persisted_json = _persisted_payload_text(
        usage_events=[usage_event],
        stage_events=stage_events,
    )
    assert source_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json
    assert '{"response": []}' not in persisted_json


async def test_statement_extraction_service_aborts_when_pipeline_adapter_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    statement_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=f"# Doc\n\n{statement_text}",
        blocks=canonical_ocr_payload(statement_text, index=1),
    )

    async def fail_adapter_record(
        _self: StatementPipelineTelemetryAdapter,
        _record: StatementPipelineTelemetryRecord,
    ) -> None:
        raise TypeError("bad telemetry contract")

    monkeypatch.setattr(
        "app.ingestion.statement_observability.StatementPipelineTelemetryAdapter.record",
        fail_adapter_record,
    )

    with pytest.raises(TypeError, match="bad telemetry contract"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(extraction_chunk_limit=1000),
            extraction_payloads=[
                {
                    "response": [
                        {
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "inferred": False,
                            "statement": statement_text,
                            "proof": None,
                            "references": [],
                            "equations": [],
                        }
                    ]
                }
            ],
        )

    assert await _statement_index_rows(session_factory, document_id) == []


async def test_statement_extraction_service_joins_successful_usage_when_normalization_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Source text must not persist."
    raw_completion_text = "not valid extraction json"
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )

    async def fake_acompletion(**kwargs):
        class _Completion:
            def model_dump(self) -> dict:
                return {
                    "id": "completion-id",
                    "model": "provider/model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": raw_completion_text},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 6,
                        "total_tokens": 16,
                    },
                }

        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    with pytest.raises(ValueError, match="Could not extract valid JSON"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(
                extraction_chunk_limit=1000,
                extraction=ExtractionConfig(
                    api_key="api-key-should-not-persist",
                    base_url="https://example.test",
                    custom_llm_provider="openrouter",
                    model="provider/model",
                    concurrency=1,
                    delay_seconds=0,
                    delay_after_request=0,
                ),
            ),
        )

    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.success is True
    stage_events = await _statement_observability_events(session_factory, document_id)
    terminal_event = _single_terminal_chunk_event(stage_events)
    assert terminal_event.status == "completed"
    assert usage_event.llm_call_id == terminal_event.payload_json["llm_call_id"]
    normalization_failed = _single_event(
        stage_events,
        "document_pipeline.statement_extraction.llm_chunk_normalization.failed",
    )
    assert normalization_failed.payload_json["chunk_id"] == "chunk_001"
    assert normalization_failed.payload_json["llm_call_id"] == usage_event.llm_call_id
    event_types = {event.event_type for event in stage_events}
    assert (
        "document_pipeline.statement_extraction.llm_chunk_request.failed"
        not in event_types
    )
    assert (
        "document_pipeline.statement_extraction.extraction_pipeline.failed"
        in event_types
    )
    persisted_json = _persisted_payload_text(
        usage_events=usage_events,
        stage_events=stage_events,
    )
    assert source_text not in persisted_json
    assert raw_completion_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json


async def test_statement_extraction_service_joins_successful_usage_when_cache_store_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Cache failure source text."
    raw_completion_text = '{"response": []}'
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )

    async def fake_acompletion(**kwargs):
        class _Completion:
            def model_dump(self) -> dict:
                return {
                    "id": "completion-id",
                    "model": "provider/model",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": raw_completion_text},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 6,
                        "total_tokens": 16,
                    },
                }

        return _Completion()

    async def fail_store_part(self, *, run_key, chunk, payload):
        raise RuntimeError("cache store failed")

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    monkeypatch.setattr(
        "app.ingestion.extraction_cache.DocumentStatementExtractionCache.store_part",
        fail_store_part,
    )

    with pytest.raises(RuntimeError, match="cache store failed"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(
                extraction_chunk_limit=1000,
                extraction=ExtractionConfig(
                    api_key="api-key-should-not-persist",
                    base_url="https://example.test",
                    custom_llm_provider="openrouter",
                    model="provider/model",
                    concurrency=1,
                    delay_seconds=0,
                    delay_after_request=0,
                ),
            ),
        )

    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.success is True
    stage_events = await _statement_observability_events(session_factory, document_id)
    terminal_event = _single_terminal_chunk_event(stage_events)
    assert terminal_event.status == "completed"
    assert usage_event.llm_call_id == terminal_event.payload_json["llm_call_id"]
    cache_failed = _single_event(
        stage_events,
        "document_pipeline.statement_extraction.extraction_cache_write.failed",
    )
    assert cache_failed.payload_json["chunk_id"] == "chunk_001"
    assert cache_failed.payload_json["llm_call_id"] == usage_event.llm_call_id
    event_types = {event.event_type for event in stage_events}
    assert (
        "document_pipeline.statement_extraction.llm_chunk_request.failed"
        not in event_types
    )
    assert (
        "document_pipeline.statement_extraction.extraction_pipeline.failed"
        in event_types
    )
    persisted_json = _persisted_payload_text(
        usage_events=usage_events,
        stage_events=stage_events,
    )
    assert source_text not in persisted_json
    assert raw_completion_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json


@pytest.mark.parametrize(
    ("artifact_kwargs", "expected_message"),
    [
        (None, "OCR markdown"),
        (
            {
                "markdown": "",
                "blocks": canonical_ocr_payload("Statement text.", index=1),
            },
            "OCR markdown",
        ),
        (
            {
                "markdown": " \n\t",
                "blocks": canonical_ocr_payload("Statement text.", index=1),
            },
            "OCR markdown",
        ),
        (
            {
                "markdown": "Statement text.",
                "blocks": None,
            },
            "OCR blocks",
        ),
    ],
)
async def test_statement_extraction_service_records_source_ocr_failed_before_pipeline(
    session_factory,
    monkeypatch,
    artifact_kwargs,
    expected_message,
) -> None:
    document_id = uuid4()
    if artifact_kwargs is None:
        await _seed_document_without_artifact(
            session_factory,
            document_id=document_id,
        )
    else:
        await _seed_document(
            session_factory,
            document_id=document_id,
            **artifact_kwargs,
        )
    pipeline_called = False

    async def fake_run_statement_pipeline_async(**kwargs):
        nonlocal pipeline_called
        pipeline_called = True
        raise AssertionError("pipeline should not be invoked")

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    with pytest.raises(ValueError, match=expected_message):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
            extraction_payloads=[],
        )

    assert pipeline_called is False
    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    assert "document_pipeline.statement_extraction.source_ocr.started" in by_type
    failure = by_type["document_pipeline.statement_extraction.source_ocr.failed"]
    assert failure.level == "error"
    assert failure.error_type == "ValueError"
    assert expected_message in (failure.error_message or "")
    assert "document_pipeline.statement_extraction.source_ocr.loaded" not in by_type
    assert (
        "document_pipeline.statement_extraction.chunks_planned.started" not in by_type
    )


async def test_statement_extraction_service_rejects_malformed_ocr_blocks_before_pipeline(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="Statement text.",
        blocks={"not": "pages"},
    )
    pipeline_called = False

    async def fake_run_statement_pipeline_async(**kwargs):
        nonlocal pipeline_called
        pipeline_called = True
        raise AssertionError("pipeline should not be invoked")

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    with pytest.raises(ValueError, match="OCR payload must be a list of pages"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    assert pipeline_called is False
    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    assert "document_pipeline.statement_extraction.source_ocr.started" in by_type
    failure = by_type["document_pipeline.statement_extraction.source_ocr.failed"]
    assert failure.error_type == "ValueError"
    assert "document_pipeline.statement_extraction.source_ocr.loaded" not in by_type


async def test_statement_extraction_service_passes_canonical_parsed_ocr_blocks(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    raw_blocks = canonical_ocr_payload("raw text", index=1)
    parsed_blocks = canonical_ocr_payload("parsed text", index=7)
    captured_ocr_blocks = None
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="Statement text.",
        blocks=raw_blocks,
    )

    def fake_parse_glm_ocr_blocks_payload(payload):
        assert payload == raw_blocks
        return parsed_blocks

    async def fake_run_statement_pipeline_async(**kwargs):
        nonlocal captured_ocr_blocks
        captured_ocr_blocks = kwargs["ocr_blocks"]
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 0},
            "resolved_statements": {"statements": []},
        }

    monkeypatch.setattr(
        "app.ingestion.statements.parse_glm_ocr_blocks_payload",
        fake_parse_glm_ocr_blocks_payload,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert captured_ocr_blocks == parsed_blocks
    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    loaded = by_type["document_pipeline.statement_extraction.source_ocr.loaded"]
    assert loaded.payload_json["page_count"] == len(parsed_blocks)
    assert loaded.payload_json["block_count"] == sum(
        len(page) for page in parsed_blocks
    )


async def test_statement_extraction_service_records_failed_usage_joinable_to_failed_chunk(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Provider failure source text."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )

    async def fake_acompletion(**kwargs):
        raise RuntimeError("provider failed")

    monkeypatch.setattr("doc_processing.llm_io.litellm_client.MAX_RETRIES", 1)
    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )

    with pytest.raises(RuntimeError, match="provider failed"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(
                extraction_chunk_limit=1000,
                extraction=ExtractionConfig(
                    api_key="api-key-should-not-persist",
                    base_url="https://example.test",
                    custom_llm_provider="openrouter",
                    model="provider/model",
                    concurrency=1,
                    delay_seconds=0,
                    delay_after_request=0,
                ),
            ),
        )

    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 1
    usage_event = usage_events[0]
    assert usage_event.success is False
    stage_events = await _statement_observability_events(session_factory, document_id)
    terminal_event = _single_terminal_chunk_event(stage_events)
    assert terminal_event.status == "failed"
    assert usage_event.llm_call_id == terminal_event.payload_json["llm_call_id"]
    assert usage_event.observability_metadata_json == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": len(source_text),
            "source_offsets": {"start": 0, "end": len(source_text)},
        }
    }
    event_types = {event.event_type for event in stage_events}
    assert (
        "document_pipeline.statement_extraction.extraction_pipeline.failed"
        in event_types
    )
    persisted_json = _persisted_payload_text(
        usage_events=usage_events,
        stage_events=stage_events,
    )
    assert source_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json


async def test_statement_extraction_service_records_resolved_statements_failed(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks=canonical_ocr_payload("Statement text.", index=1),
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": None,
        }

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    with pytest.raises(ValueError, match="Resolved statements JSON"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    assert (
        "document_pipeline.statement_extraction.resolved_statements.started" in by_type
    )
    failure = by_type[
        "document_pipeline.statement_extraction.resolved_statements.failed"
    ]
    assert failure.level == "error"
    assert failure.error_type == "ValueError"
    assert "Resolved statements JSON" in (failure.error_message or "")
    assert (
        "document_pipeline.statement_extraction.resolved_statements.stored"
        not in by_type
    )
