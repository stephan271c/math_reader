from __future__ import annotations

from typing import cast
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexUnavailableError,
    set_artifact_source_hashes,
)
from app.ingestion.statements import StatementExtractionService
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


async def _seed_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    blocks: object,
    source_pdf: bytes | None = None,
    include_pdf_line_index: bool = True,
) -> None:
    source_pdf = source_pdf if source_pdf is not None else default_ocr_source_pdf()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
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
        set_artifact_source_hashes(artifact)
        if include_pdf_line_index:
            pdf_line_index = build_pdf_line_index(source_pdf)
            artifact.pdf_line_index_json = pdf_line_index.to_payload()
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
            artifact.pdf_line_index_source_pdf_sha256 = artifact.source_pdf_sha256
        session.add(document)
        session.add(artifact)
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


async def test_statement_extraction_trusts_application_written_persisted_ocr_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=_provider_rejected_persisted_blocks(source_text),
    )

    await StatementExtractionService(session_factory).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
        extraction_payloads=[_empty_normalized_extraction_payload()],
    )

    events = await _statement_observability_events(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in event_by_type
    assert (
        "document_pipeline.statement_extraction.source_ocr.failed" not in event_by_type
    )


async def test_statement_extraction_service_persists_joinable_observability(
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

    by_type = {event.event_type: event for event in stage_events}
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in by_type
    assert (
        by_type["document_pipeline.statement_extraction.tex_extract.skipped"].status
        == "skipped"
    )
    assert (
        by_type["document_pipeline.statement_extraction.tex_aux.unavailable"].status
        == "unavailable"
    )
    assert (
        by_type["document_pipeline.statement_extraction.tex_reconcile.skipped"].status
        == "skipped"
    )
    assert (
        by_type[
            "document_pipeline.statement_extraction.tex_reference_projection.skipped"
        ].status
        == "skipped"
    )
    assert "document_pipeline.statement_extraction.chunks_planned.completed" in by_type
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


async def test_statement_extraction_requires_ocr_retry_for_preindex_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
        source_pdf=b"not a readable PDF",
        include_pdf_line_index=False,
    )

    with pytest.raises(DocumentPdfLineIndexUnavailableError, match="retry OCR"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
            extraction_payloads=[{"response": []}],
        )

    events = await _statement_observability_events(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    failed = event_by_type["document_pipeline.statement_extraction.source_ocr.failed"]
    assert failed.error_type == "DocumentPdfLineIndexUnavailableError"
    assert failed.error_message is not None
    assert "retry OCR" in failed.error_message
    assert (
        "document_pipeline.statement_extraction.extraction_pipeline.started"
        not in event_by_type
    )


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])


def _empty_normalized_extraction_payload() -> dict[str, object]:
    return {
        "source_file": "chunk_001.md",
        "model": "test-model",
        "usage": {},
        "finish_reason": "stop",
        "reasoning": [],
        "raw_response_chars": 2,
        "response": [],
    }
