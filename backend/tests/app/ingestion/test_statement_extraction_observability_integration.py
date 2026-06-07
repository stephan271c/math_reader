from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.statements import StatementExtractionService
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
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
    assert "document_pipeline.statement_extraction.chunks_planned.completed" in by_type
    assert "document_pipeline.statement_extraction.progress.updated" in by_type
    assert (
        "document_pipeline.statement_extraction.resolved_statements.stored" in by_type
    )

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

    async with session_factory() as session:
        usage_event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.document_id == document_id)
            )
        ).one()
    stage_events = await _statement_observability_events(session_factory, document_id)

    chunk_events = [
        event
        for event in stage_events
        if event.event_type.startswith(
            "document_pipeline.statement_extraction.llm_chunk_request."
        )
    ]
    assert {event.status for event in chunk_events} == {"started", "completed"}
    chunk_call_ids = {event.payload_json["llm_call_id"] for event in chunk_events}
    assert chunk_call_ids == {usage_event.llm_call_id}
    assert usage_event.observability_metadata_json == {
        "chunk": {
            "chunk_id": "chunk_001",
            "chunk_index": 1,
            "chunk_total": 1,
            "chunk_char_count": len(source_text),
            "source_offsets": {"start": 0, "end": len(source_text)},
        }
    }
    persisted_json = " ".join(
        str(value)
        for value in [
            usage_event.raw_usage_json,
            usage_event.raw_response_metadata_json,
            usage_event.observability_metadata_json,
            *[event.payload_json for event in stage_events],
        ]
    )
    assert source_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json
    assert '{"response": []}' not in persisted_json


async def test_statement_extraction_service_records_source_ocr_failed(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown="",
        blocks=canonical_ocr_payload("Statement text.", index=1),
    )

    with pytest.raises(ValueError, match="OCR markdown"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
            extraction_payloads=[],
        )

    by_type = {
        event.event_type: event
        for event in await _statement_observability_events(session_factory, document_id)
    }
    failure = by_type["document_pipeline.statement_extraction.source_ocr.failed"]
    assert failure.level == "error"
    assert failure.error_type == "ValueError"
    assert "OCR markdown" in (failure.error_message or "")
    assert "document_pipeline.statement_extraction.source_ocr.loaded" not in by_type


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
