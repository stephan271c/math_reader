from __future__ import annotations

import json
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail, Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexUnavailableError,
)
from app.document_pipeline.state import StatementPublicationSourceStaleError
from app.ingestion.statements import StatementExtractionService
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.normalization import ExtractionOutputContractError
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.app.factories import default_ocr_source_pdf
from tests.app.statement_pipeline_fakes import (
    deterministic_extraction_config,
    install_statement_litellm_transport,
)
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload
from tests.app.observability.recording import (
    CapturedDiagnostic,
    CapturedUsage,
    diagnostic_events,
    llm_usage_records,
)


def _persistent_settings(
    detail: PipelineDiagnosticDetail = PipelineDiagnosticDetail.STANDARD,
) -> Settings:
    return Settings(
        _env_file=None,
        pipeline_diagnostic_detail=detail,
    )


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
            status=DocumentStatus.statements_pending,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
            ocr_revision=1,
        )
        if include_pdf_line_index:
            pdf_line_index = build_pdf_line_index(source_pdf)
            artifact.pdf_line_index_json = pdf_line_index.to_payload()
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        session.add(document)
        session.add(artifact)
        await session.commit()


async def _statement_observability_events(
    session_factory,
    document_id,
) -> list[CapturedDiagnostic]:
    del session_factory
    return [
        CapturedDiagnostic(event)
        for event in diagnostic_events
        if event.correlation.document_id == document_id
        and event.correlation.pipeline_phase == "statement_extraction"
    ]


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    assert generation_id is not None
    return generation_id


async def _llm_usage_events(session_factory, document_id) -> list[CapturedUsage]:
    del session_factory
    return [
        CapturedUsage(record)
        for record in llm_usage_records
        if record.correlation.document_id == document_id
    ]


def _chunk_events(events: list[CapturedDiagnostic]) -> list[CapturedDiagnostic]:
    return [
        event
        for event in events
        if event.event_type.startswith(
            "document_pipeline.statement_extraction.chunk_completed."
        )
    ]


def _output_attempt_events(
    events: list[CapturedDiagnostic],
) -> list[CapturedDiagnostic]:
    return [event for event in events if ".output_attempt." in event.event_type]


def _single_terminal_chunk_event(
    events: list[CapturedDiagnostic],
) -> CapturedDiagnostic:
    terminal_events = [
        event for event in _chunk_events(events) if event.status == "completed"
    ]
    assert len(terminal_events) == 1
    assert len({event.payload_json["llm_call_id"] for event in terminal_events}) == 1
    return terminal_events[0]


def _persisted_payload_text(
    *,
    usage_events: list[CapturedUsage],
    stage_events: list[CapturedDiagnostic],
) -> str:
    values = []
    for usage_event in usage_events:
        values.append(usage_event.error_message)
    values.extend(event.payload_json for event in stage_events)
    values.extend(event.error_message for event in stage_events)
    return " ".join(str(value) for value in values)


async def test_statement_extraction_trusts_application_written_persisted_ocr_blocks(
    session_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=_provider_rejected_persisted_blocks(source_text),
    )

    calls = install_statement_litellm_transport(monkeypatch)
    caplog.set_level("INFO", logger="app.observability.metrics")
    await StatementExtractionService(
        session_factory,
        settings=_persistent_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(extraction=deterministic_extraction_config()),
    )

    events = await _statement_observability_events(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in event_by_type
    assert (
        "document_pipeline.statement_extraction.source_ocr.failed" not in event_by_type
    )
    source_loaded = event_by_type[
        "document_pipeline.statement_extraction.source_ocr.loaded"
    ]
    assert source_loaded.payload_json["alignment_mode"] == "dynamic"
    assert (
        source_loaded.payload_json["alignment_fallback_reason"]
        == "alignment_unavailable"
    )
    assert len(calls) == 1
    progress_logs = [
        record.message
        for record in caplog.records
        if '"metric":"math_reader_pipeline_progress_units"' in record.message
    ]
    assert progress_logs
    assert any(
        '"measure":"completed","phase":"statement_extraction"' in message
        for message in progress_logs
    )
    assert any(
        '"measure":"total","phase":"statement_extraction"' in message
        for message in progress_logs
    )


async def test_stale_statement_storage_is_observed_as_skipped(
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

    async def reject_stale_storage(self, **kwargs):
        del self, kwargs
        raise StatementPublicationSourceStaleError("older source snapshot")

    monkeypatch.setattr(
        StatementExtractionService,
        "_store_resolved_statements",
        reject_stale_storage,
    )
    install_statement_litellm_transport(monkeypatch)

    with pytest.raises(StatementPublicationSourceStaleError):
        await StatementExtractionService(
            session_factory,
            settings=_persistent_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=await _generation(session_factory, document_id),
            config=StatementPipelineConfig(
                extraction=deterministic_extraction_config()
            ),
        )

    events = await _statement_observability_events(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    skipped = by_type[
        "document_pipeline.statement_extraction.resolved_statements.skipped"
    ]
    assert skipped.status == "skipped"
    assert skipped.payload_json["stale_source"] is True
    assert (
        "document_pipeline.statement_extraction.resolved_statements.failed"
        not in by_type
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

    calls = install_statement_litellm_transport(
        monkeypatch,
        model="provider/model",
    )

    await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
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
    assert len(calls) == 1
    assert calls[0]["model"] == "provider/model"

    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 1
    usage_event = usage_events[0]
    stage_events = await _statement_observability_events(session_factory, document_id)

    by_type = {event.event_type: event for event in stage_events}
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in by_type
    source_ocr_payload = by_type[
        "document_pipeline.statement_extraction.source_ocr.loaded"
    ].payload_json
    assert source_ocr_payload["ocr_layout_cache_hit"] is False
    for field_name in (
        "ocr_layout_database_hydration_ms",
        "ocr_layout_alignment_hydration_ms",
        "ocr_layout_context_construction_ms",
        "ocr_layout_cache_build_duration_ms",
        "ocr_layout_cache_entry_count",
        "ocr_layout_cache_eviction_count",
    ):
        assert isinstance(source_ocr_payload[field_name], int)
        assert source_ocr_payload[field_name] >= 0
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
    assert len(chunk_events) == 1
    assert {event.status for event in chunk_events} == {"completed"}
    terminal_event = _single_terminal_chunk_event(stage_events)
    assert terminal_event.status == "completed"
    chunk_call_ids = {event.payload_json["llm_call_id"] for event in chunk_events}
    assert chunk_call_ids == {usage_event.llm_call_id}
    assert terminal_event.payload_json["chunk_id"] == "chunk_001"
    assert terminal_event.payload_json["llm_call_id"] == usage_event.llm_call_id
    assert terminal_event.payload_json["checkpoint_persisted"] is True
    assert "run_key_sha256" not in terminal_event.payload_json
    assert not any(
        event.event_type.startswith(
            (
                "document_pipeline.statement_extraction.llm_chunk_request.",
                "document_pipeline.statement_extraction.llm_chunk_normalization.",
                "document_pipeline.statement_extraction.extraction_checkpoint_write.",
                "document_pipeline.statement_extraction.progress.",
            )
        )
        for event in stage_events
    )
    assert (
        "document_pipeline.statement_extraction.resolved_statements.started" in by_type
    )
    assert (
        "document_pipeline.statement_extraction.resolved_statements.stored" in by_type
    )
    assert not hasattr(usage_event, "raw_usage_json")
    assert usage_event.operation == "statement_extraction"
    assert usage_event.success is True
    assert usage_event.input_tokens == 10
    assert usage_event.output_tokens == 6
    assert usage_event.total_tokens == 16
    persisted_json = _persisted_payload_text(
        usage_events=[usage_event],
        stage_events=stage_events,
    )
    assert source_text not in persisted_json
    assert "api-key-should-not-persist" not in persisted_json
    assert '{"response": []}' not in persisted_json


@pytest.mark.parametrize(
    "detail",
    [PipelineDiagnosticDetail.STANDARD, PipelineDiagnosticDetail.VERBOSE],
)
async def test_output_retry_persists_safe_attempt_metadata_and_distinct_usage(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    detail: PipelineDiagnosticDetail,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every retry has separate accounting."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )
    provider_calls = 0
    statement_text = "statement-text-must-not-persist-in-diagnostics"
    proof_text = "proof-text-must-not-persist-in-diagnostics"
    accepted_statement = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": statement_text,
        "proof": proof_text,
        "references": [],
        "equations": [],
    }

    class _Completion:
        def __init__(self, content: str) -> None:
            self.content = content

        def model_dump(self) -> dict[str, object]:
            return {
                "model": "provider/model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": self.content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            }

    async def fake_acompletion(**kwargs):
        nonlocal provider_calls
        del kwargs
        provider_calls += 1
        return _Completion(
            (
                "raw-secret-not-json"
                if provider_calls == 1
                else json.dumps({"response": [accepted_statement]})
            )
        )

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=detail,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(
            extraction=ExtractionConfig(
                api_key="api-key-should-not-persist",
                base_url="https://example.test",
                custom_llm_provider="openrouter",
                model="provider/model",
                concurrency=1,
                delay_seconds=0,
                delay_after_request=0,
            )
        ),
    )

    assert statement_count == 1
    assert provider_calls == 2
    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 2
    assert len({event.llm_call_id for event in usage_events}) == 2
    assert all(event.success is True for event in usage_events)

    stage_events = await _statement_observability_events(session_factory, document_id)
    output_attempts = _output_attempt_events(stage_events)
    assert len(output_attempts) == 2
    attempts_by_number = {
        event.payload_json["output_attempt"]: event for event in output_attempts
    }
    assert set(attempts_by_number) == {1, 2}
    failed_attempt = attempts_by_number[1]
    completed_attempt = attempts_by_number[2]
    assert failed_attempt.status == "failed"
    assert failed_attempt.payload_json["output_classification"] == "malformed_json"
    assert failed_attempt.payload_json["checkpoint_persisted"] is False
    assert completed_attempt.status == "completed"
    assert completed_attempt.payload_json["output_classification"] == "accepted"
    assert completed_attempt.payload_json["parse_provenance"] == "whole_response"
    assert completed_attempt.payload_json["parsed_top_level_type"] == "object"
    assert completed_attempt.payload_json["raw_candidate_count"] == 1
    assert completed_attempt.payload_json["admitted_candidate_count"] == 1
    assert completed_attempt.payload_json["repaired_optional_candidate_count"] == 0
    assert completed_attempt.payload_json["checkpoint_persisted"] is True
    assert {event.payload_json["llm_call_id"] for event in output_attempts} == {
        event.llm_call_id for event in usage_events
    }
    if detail is PipelineDiagnosticDetail.VERBOSE:
        assert all(
            "chunk_char_count" in event.payload_json for event in output_attempts
        )
        assert all("source_offsets" in event.payload_json for event in output_attempts)
        terminal_event = _single_terminal_chunk_event(stage_events)
        assert (
            terminal_event.payload_json["llm_call_id"]
            == completed_attempt.payload_json["llm_call_id"]
        )
    else:
        assert all(
            "chunk_char_count" not in event.payload_json for event in output_attempts
        )
        assert all(
            "source_offsets" not in event.payload_json for event in output_attempts
        )
        assert _chunk_events(stage_events) == []

    persisted_text = _persisted_payload_text(
        usage_events=usage_events,
        stage_events=stage_events,
    )
    assert "raw-secret-not-json" not in persisted_text
    assert source_text not in persisted_text
    assert statement_text not in persisted_text
    assert proof_text not in persisted_text
    assert "Output correction:" not in persisted_text
    assert "api-key-should-not-persist" not in persisted_text


async def test_standard_exhausted_output_retry_persists_two_safe_failures(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Exhausted output remains diagnosable."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )
    provider_calls = 0

    class _Completion:
        def model_dump(self) -> dict[str, object]:
            return {
                "model": "provider/model",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "raw-exhausted-secret-["},
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                },
            }

    async def fake_acompletion(**kwargs):
        nonlocal provider_calls
        del kwargs
        provider_calls += 1
        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (fake_acompletion, RuntimeError, RuntimeError, RuntimeError),
    )

    with pytest.raises(ExtractionOutputContractError):
        await StatementExtractionService(
            session_factory,
            settings=_persistent_settings(PipelineDiagnosticDetail.STANDARD),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=await _generation(session_factory, document_id),
            config=StatementPipelineConfig(
                extraction=ExtractionConfig(
                    api_key="api-key-should-not-persist",
                    base_url="https://example.test",
                    custom_llm_provider="openrouter",
                    model="provider/model",
                    concurrency=1,
                    delay_seconds=0,
                    delay_after_request=0,
                )
            ),
        )

    assert provider_calls == 2
    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 2
    stage_events = await _statement_observability_events(session_factory, document_id)
    output_attempts = _output_attempt_events(stage_events)
    assert len(output_attempts) == 2
    assert _chunk_events(stage_events) == []
    attempts_by_number = {
        event.payload_json["output_attempt"]: event for event in output_attempts
    }
    assert set(attempts_by_number) == {1, 2}
    assert all(event.status == "failed" for event in output_attempts)
    assert all(
        event.payload_json["output_classification"] == "malformed_json"
        for event in output_attempts
    )
    assert all(
        event.payload_json["finish_reason"] == "length" for event in output_attempts
    )
    assert all(
        event.payload_json["raw_response_chars"] == 22 for event in output_attempts
    )
    assert all(
        event.payload_json["checkpoint_persisted"] is False for event in output_attempts
    )
    assert all(
        "chunk_char_count" not in event.payload_json for event in output_attempts
    )
    assert all("source_offsets" not in event.payload_json for event in output_attempts)
    assert len({event.payload_json["llm_call_id"] for event in output_attempts}) == 2
    assert {event.payload_json["llm_call_id"] for event in output_attempts} == {
        event.llm_call_id for event in usage_events
    }
    persisted_text = _persisted_payload_text(
        usage_events=usage_events,
        stage_events=stage_events,
    )
    assert "raw-exhausted-secret-[" not in persisted_text
    assert source_text not in persisted_text
    assert "api-key-should-not-persist" not in persisted_text


async def test_statement_extraction_off_keeps_llm_usage_without_stage_events(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )
    install_statement_litellm_transport(monkeypatch)

    def forbidden_summary_work(*args, **kwargs):
        del args, kwargs
        raise AssertionError("off statement extraction built summary observability")

    monkeypatch.setattr(
        ReconciliationObservabilitySummary,
        "from_results",
        forbidden_summary_work,
    )
    monkeypatch.setattr(
        ReconciliationObservabilitySummary,
        "to_payload",
        forbidden_summary_work,
    )

    await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(extraction=deterministic_extraction_config()),
    )

    assert await _statement_observability_events(session_factory, document_id) == []
    usage_events = await _llm_usage_events(session_factory, document_id)
    assert len(usage_events) == 1
    assert usage_events[0].operation == "statement_extraction"


async def test_statement_extraction_standard_keeps_safe_attempt_without_chunks(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. Every test document has a statement."
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=canonical_ocr_payload(source_text, index=1),
    )
    provider_calls = install_statement_litellm_transport(monkeypatch)

    await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(extraction=deterministic_extraction_config()),
    )

    events = await _statement_observability_events(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.statement_extraction.source_ocr.loaded" in by_type
    assert "document_pipeline.statement_extraction.chunks_planned.completed" in by_type
    assert (
        "document_pipeline.statement_extraction.checkpoint_summary.completed" in by_type
    )
    assert (
        "document_pipeline.statement_extraction.resolved_statements.stored" in by_type
    )
    assert len(provider_calls) == 1
    output_attempts = _output_attempt_events(events)
    assert len(output_attempts) == 1
    attempt = output_attempts[0]
    assert attempt.status == "completed"
    assert attempt.payload_json["output_attempt"] == 1
    assert attempt.payload_json["output_classification"] == "accepted"
    assert attempt.payload_json["raw_candidate_count"] == 0
    assert attempt.payload_json["admitted_candidate_count"] == 0
    assert attempt.payload_json["checkpoint_persisted"] is True
    assert "chunk_char_count" not in attempt.payload_json
    assert "source_offsets" not in attempt.payload_json
    assert _chunk_events(events) == []
    assert not any(event.status == "started" for event in events)
    cache_payload = by_type[
        "document_pipeline.statement_extraction.checkpoint_summary.completed"
    ].payload_json
    assert cache_payload["checkpointed_chunk_count"] == 0
    assert "checkpointed_chunk_ids" not in cache_payload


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
        await StatementExtractionService(
            session_factory,
            settings=_persistent_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=await _generation(session_factory, document_id),
            config=StatementPipelineConfig(),
        )

    events = await _statement_observability_events(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    failed = event_by_type["document_pipeline.statement_extraction.source_ocr.failed"]
    assert failed.error_type == "DocumentPdfLineIndexUnavailableError"
    assert failed.error_message is None
    assert (
        "document_pipeline.statement_extraction.extraction_pipeline.started"
        not in event_by_type
    )


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])
