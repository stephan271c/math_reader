from __future__ import annotations

import logging
from uuid import UUID

import pytest

from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ocr import DocumentOcrService
from doc_processing.selection.alignment import AlignmentSourceUnsupportedError
from tests.app.ingestion.document_ocr.scenarios import (
    _assert_document_status,
    _event_by_type,
    _events_for_document,
    _FailingReadyProvider,
    _FakeProvider,
    _ocr_service_with,
    _payload_subset,
    _SuccessfulAlignmentIndexService,
)
from tests.app.observability.logging_helpers import capture_app_logger


async def test_document_ocr_service_records_success_stage_events(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
    )

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        await service.process_document(document_id)

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    expected_types = {
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.started",
        "document_pipeline.ocr.parse.succeeded",
        "document_pipeline.ocr.storage.started",
        "document_pipeline.ocr.storage.completed",
        "document_pipeline.ocr.alignment_build_or_replace.started",
        "document_pipeline.ocr.alignment_build_or_replace.completed",
    }
    assert expected_types <= set(by_type)

    runtime_ready = by_type["document_pipeline.ocr.runtime_ensure.ready"]
    assert runtime_ready.duration_ms is not None
    assert runtime_ready.pipeline_phase == "ocr"
    assert runtime_ready.payload_json["ocr_api_host"] == "127.0.0.1"
    assert runtime_ready.payload_json["ocr_api_port"] == 8080
    assert runtime_ready.payload_json["ocr_manage_container"] is True
    assert runtime_ready.payload_json["verify_generation"] is False

    expected_summary_payload = {
        "markdown_char_count": len("# Parsed OCR"),
        "page_count": 1,
        "block_count": 1,
        "ocr_model": "fake-model",
    }
    parse_succeeded = by_type["document_pipeline.ocr.parse.succeeded"]
    assert parse_succeeded.duration_ms is not None
    assert _payload_subset(parse_succeeded.payload_json, expected_summary_payload)

    storage_started = by_type["document_pipeline.ocr.storage.started"]
    assert _payload_subset(storage_started.payload_json, expected_summary_payload)

    storage_completed = by_type["document_pipeline.ocr.storage.completed"]
    assert storage_completed.duration_ms is not None
    assert _payload_subset(storage_completed.payload_json, expected_summary_payload)
    assert storage_completed.payload_json["alignment_pages_built_or_replaced"] is True

    alignment_completed = by_type[
        "document_pipeline.ocr.alignment_build_or_replace.completed"
    ]
    assert alignment_completed.duration_ms is not None
    assert alignment_completed.payload_json["alignment_pages_built_or_replaced"] is True
    for logged_event in events:
        assert logged_event.document_id == document_id
        assert logged_event.celery_task_id is None
        assert logged_event.parent_request_id is None
        assert logged_event.pipeline_phase == "ocr"
        assert logged_event.payload_json["ocr_provider"] == "fake-ocr"
        assert logged_event.payload_json["ocr_provider_version"] == "1.0"

    stage_logs = [
        record for record in caplog.records if record.name == "app.ingestion.ocr"
    ]
    assert stage_logs
    assert all(record.ocr_provider == "fake-ocr" for record in stage_logs)
    assert all(record.ocr_provider_version == "1.0" for record in stage_logs)


async def test_document_ocr_service_records_load_failure_for_unexpected_source_pdf_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    provider = _FakeProvider()

    async def fail_load_source_pdf(self, loaded_document_id: UUID) -> bytes:
        assert loaded_document_id == document_id
        raise RuntimeError("load failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_load_source_pdf",
        fail_load_source_pdf,
    )
    service = DocumentOcrService(
        session_factory,
        provider=provider,
        settings=get_settings(),
    )

    with pytest.raises(RuntimeError, match="load failed"):
        await service.process_document(document_id)

    assert provider.ready_calls == 0
    assert provider.parse_calls == 0
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.precondition.failed" not in by_type
    assert "document_pipeline.ocr.load_source_pdf.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.load_source_pdf.failed"]
    assert failure.level == "error"
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "load failed"
    assert failure.payload_json["stage"] == "load_source_pdf"
    assert failure.payload_json["status"] == "failed"


async def test_document_ocr_service_records_runtime_ensure_failure(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    service = DocumentOcrService(
        session_factory,
        provider=_FailingReadyProvider(),
        settings=get_settings(),
    )

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        with pytest.raises(RuntimeError, match="runtime failed"):
            await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.runtime_ensure.started" in by_type
    assert "document_pipeline.ocr.runtime_ensure.failed" in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.runtime_ensure.failed"]
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "runtime failed"
    assert failure.payload_json["stage"] == "runtime_ensure"
    assert failure.payload_json["ocr_provider"] == "fake-ocr"
    assert failure.payload_json["ocr_provider_version"] == "1.0"
    readiness_failure_log = next(
        record
        for record in caplog.records
        if record.message == "OCR runtime_ensure failed."
    )
    assert readiness_failure_log.ocr_provider == "fake-ocr"
    assert readiness_failure_log.ocr_provider_version == "1.0"


async def test_document_ocr_service_records_storage_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_store_ocr_success_and_build_or_replace_alignment_pages(
        self, *args, **kwargs
    ):
        raise RuntimeError("storage failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_build_or_replace_alignment_pages",
        fail_store_ocr_success_and_build_or_replace_alignment_pages,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
    )

    with pytest.raises(RuntimeError, match="storage failed"):
        await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.storage.started" in by_type
    assert "document_pipeline.ocr.storage.failed" in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "RuntimeError"
    assert failure.error_message == "storage failed"
    assert failure.payload_json["stage"] == "storage"


async def test_document_ocr_service_records_expected_unsupported_alignment_warning(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def reject_unsupported_source(self, **kwargs):
        del self, kwargs
        raise AlignmentSourceUnsupportedError("source geometry is unsupported")

    service = _ocr_service_with(
        monkeypatch,
        session_factory,
        alignment_build_or_replace=reject_unsupported_source,
    )

    with capture_app_logger(caplog, logging.WARNING, "app.ingestion.ocr"):
        await service.process_document(document_id)

    await _assert_document_status(
        session_factory, document_id, DocumentStatus.ocr_ready
    )
    warning = await _event_by_type(
        session_factory,
        document_id,
        "document_pipeline.ocr.alignment_build_or_replace.warning",
    )
    assert warning.level == "warning"
    assert warning.error_type == "AlignmentSourceUnsupportedError"
    assert warning.error_message == "source geometry is unsupported"
    assert warning.duration_ms is not None
    assert warning.payload_json["alignment_pages_built_or_replaced"] is False
    warning_logs = [
        record for record in caplog.records if record.name == "app.ingestion.ocr"
    ]
    assert warning_logs
    assert all(record.ocr_provider == "fake-ocr" for record in warning_logs)


async def test_document_ocr_service_db_logging_failure_does_not_break_ocr(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_record_event(self, **kwargs):
        raise RuntimeError("db logging failed")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    monkeypatch.setattr(
        "app.observability.repository.ObservabilityRepository.record_event",
        fail_record_event,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"
