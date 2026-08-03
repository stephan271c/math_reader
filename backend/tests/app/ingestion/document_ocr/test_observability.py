from __future__ import annotations

import logging
from uuid import UUID

import pytest

from app.core.config import PipelineDiagnosticDetail, Settings, get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import OcrParseResult, OcrProviderIdentity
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


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    return document.pipeline_generation_id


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
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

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
    assert runtime_ready.correlation_json["pipeline_phase"] == "ocr"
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

    storage_completed = by_type["document_pipeline.ocr.storage.completed"]
    assert storage_completed.duration_ms is not None
    assert storage_completed.payload_json["alignment_pages_built_or_replaced"] is True
    assert "markdown_char_count" not in storage_completed.payload_json

    alignment_completed = by_type[
        "document_pipeline.ocr.alignment_build_or_replace.completed"
    ]
    assert alignment_completed.duration_ms is not None
    assert alignment_completed.payload_json["alignment_pages_built_or_replaced"] is True
    for logged_event in events:
        assert logged_event.correlation_json == {
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
        }
        assert logged_event.payload_json["ocr_provider"] == "fake-ocr"
        assert logged_event.payload_json["ocr_provider_version"] == "1.0"

    stage_logs = [
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
    ]
    assert stage_logs
    assert all(
        '"ocr_provider":"fake-ocr"' in record.getMessage() for record in stage_logs
    )
    assert all(
        '"ocr_provider_version":"1.0"' in record.getMessage() for record in stage_logs
    )


async def test_document_ocr_service_standard_retains_terminal_stage_events(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    class _StandardProvider(_FakeProvider):
        def runtime_diagnostic_fields(self, *, verify_generation: bool):
            del verify_generation
            raise AssertionError("standard OCR built verbose runtime fields")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_StandardProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert set(by_type) == {
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.succeeded",
        "document_pipeline.ocr.alignment_build_or_replace.completed",
        "document_pipeline.ocr.storage.completed",
    }
    assert all(event.duration_ms is not None for event in events)
    runtime_fields = by_type["document_pipeline.ocr.runtime_ensure.ready"].payload_json
    assert "verify_generation" not in runtime_fields
    assert "ocr_api_host" not in runtime_fields
    parse_payload = by_type["document_pipeline.ocr.parse.succeeded"].payload_json
    assert _payload_subset(
        parse_payload,
        {
            "markdown_char_count": len("# Parsed OCR"),
            "page_count": 1,
            "block_count": 1,
            "ocr_model": "fake-model",
        },
    )
    assert (
        by_type[
            "document_pipeline.ocr.alignment_build_or_replace.completed"
        ].payload_json["alignment_pages_built_or_replaced"]
        is True
    )
    assert (
        by_type["document_pipeline.ocr.storage.completed"].payload_json[
            "alignment_pages_built_or_replaced"
        ]
        is True
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
    ]
    assert any("OCR runtime ready." in message for message in messages)
    assert any("OCR parse succeeded." in message for message in messages)
    assert not any('"status":"started"' in message for message in messages)
    assert not any('"ocr_api_host"' in message for message in messages)


async def test_document_ocr_service_standard_retains_failed_alignment_event(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_alignment(self, **kwargs):
        del self, kwargs
        raise RuntimeError("alignment failed")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService.build_or_replace_all_alignment_pages_from_source",
        fail_alignment,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    with pytest.raises(RuntimeError, match="alignment failed"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.alignment_build_or_replace.started" not in by_type
    failure = by_type["document_pipeline.ocr.alignment_build_or_replace.failed"]
    assert failure.duration_ms is not None
    assert failure.error_type == "RuntimeError"
    assert failure.error_message is None
    assert failure.payload_json["alignment_pages_built_or_replaced"] is False
    assert "document_pipeline.ocr.storage.failed" in by_type


async def test_document_ocr_service_off_skips_optional_observability_work(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    alignment_calls = 0

    class _OffProvider(_FakeProvider):
        def runtime_diagnostic_fields(self, *, verify_generation: bool):
            del verify_generation
            raise AssertionError("off OCR built a runtime payload")

    class _OffAlignmentIndexService(_SuccessfulAlignmentIndexService):
        async def build_or_replace_all_alignment_pages_from_source(self, **kwargs):
            nonlocal alignment_calls
            alignment_calls += 1
            return await super().build_or_replace_all_alignment_pages_from_source(
                **kwargs
            )

    def forbidden_optional_work(*args, **kwargs):
        del args, kwargs
        raise AssertionError("off OCR performed optional observability work")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _OffAlignmentIndexService,
    )
    monkeypatch.setattr(
        OcrProviderIdentity,
        "diagnostic_fields",
        forbidden_optional_work,
    )
    monkeypatch.setattr(
        OcrParseResult,
        "diagnostic_summary_fields",
        forbidden_optional_work,
    )
    monkeypatch.setattr("app.ingestion.ocr.perf_counter", forbidden_optional_work)
    monkeypatch.setattr(
        "app.observability.stage_recorder.perf_counter",
        forbidden_optional_work,
    )
    provider = _OffProvider()
    service = DocumentOcrService(
        session_factory,
        provider=provider,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.ingestion.ocr"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

    assert provider.ready_calls == 1
    assert provider.parse_calls == 1
    assert alignment_calls == 1
    await _assert_document_status(
        session_factory,
        document_id,
        DocumentStatus.ocr_ready,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.ocr_markdown == "# Parsed OCR"
    assert await _events_for_document(session_factory, document_id) == []
    assert [
        record for record in caplog.records if record.name == "app.ingestion.ocr"
    ] == []


async def test_document_ocr_service_records_load_failure_for_unexpected_source_pdf_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    provider = _FakeProvider()

    async def fail_load_source_pdf(
        self,
        loaded_document_id: UUID,
        expected_pipeline_generation_id: UUID,
    ) -> bytes:
        assert loaded_document_id == document_id
        assert isinstance(expected_pipeline_generation_id, UUID)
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
    service.settings.diagnostic_event_persistence_enabled = True

    with pytest.raises(RuntimeError, match="load failed"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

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
    assert failure.error_message is None
    assert failure.payload_json["stage"] == "load_source_pdf"
    assert failure.status == "failed"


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
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        with pytest.raises(RuntimeError, match="runtime failed"):
            await service.process_document(
                document_id,
                expected_pipeline_generation_id=await _generation(
                    session_factory, document_id
                ),
            )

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
    assert failure.error_message is None
    assert failure.payload_json["stage"] == "runtime_ensure"
    assert failure.payload_json["ocr_provider"] == "fake-ocr"
    assert failure.payload_json["ocr_provider_version"] == "1.0"
    readiness_failure_log = next(
        record
        for record in caplog.records
        if record.getMessage().startswith("OCR runtime_ensure failed. diagnostic=")
    )
    assert '"ocr_provider":"fake-ocr"' in readiness_failure_log.getMessage()
    assert '"ocr_provider_version":"1.0"' in readiness_failure_log.getMessage()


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
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    with pytest.raises(RuntimeError, match="storage failed"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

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
    assert failure.error_message is None
    assert failure.payload_json["stage"] == "storage"


@pytest.mark.parametrize(
    "diagnostic_detail",
    (PipelineDiagnosticDetail.STANDARD, PipelineDiagnosticDetail.VERBOSE),
)
async def test_document_ocr_service_records_expected_unsupported_alignment_warning(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
    diagnostic_detail: PipelineDiagnosticDetail,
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
    service.settings.pipeline_diagnostic_detail = diagnostic_detail
    service.settings.diagnostic_event_persistence_enabled = True

    with capture_app_logger(caplog, logging.WARNING, "app"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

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
    assert warning.error_message is None
    assert warning.duration_ms is not None
    assert warning.payload_json["alignment_pages_built_or_replaced"] is False
    warning_logs = [
        record
        for record in caplog.records
        if record.name in {"app.ingestion.ocr", "app.observability.diagnostics"}
        and "support alignment" in record.message
    ]
    assert len(warning_logs) == 1
    assert warning_logs[0].name == "app.observability.diagnostics"
    assert warning_logs[0].exc_info is not None
    assert warning_logs[0].exc_info[0] is AlignmentSourceUnsupportedError
    assert '"ocr_provider":"fake-ocr"' in warning_logs[0].getMessage()


async def test_document_ocr_service_off_retains_unsupported_alignment_warning(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def reject_unsupported_source(self, **kwargs):
        del self, kwargs
        raise AlignmentSourceUnsupportedError("source geometry is unsupported")

    def reject_provider_fields(*args, **kwargs):
        del args, kwargs
        raise AssertionError("off warning constructed provider fields")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService.build_or_replace_all_alignment_pages_from_source",
        reject_unsupported_source,
    )
    monkeypatch.setattr(
        OcrProviderIdentity,
        "diagnostic_fields",
        reject_provider_fields,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    )

    with capture_app_logger(caplog, logging.WARNING, "app"):
        await service.process_document(
            document_id,
            expected_pipeline_generation_id=await _generation(
                session_factory, document_id
            ),
        )

    await _assert_document_status(
        session_factory,
        document_id,
        DocumentStatus.ocr_ready,
    )
    assert await _events_for_document(session_factory, document_id) == []
    warning_logs = [
        record
        for record in caplog.records
        if record.name in {"app.ingestion.ocr", "app.observability.diagnostics"}
        and "support alignment" in record.message
    ]
    assert [record.message for record in warning_logs] == [
        f"Source does not support alignment for document {document_id}; "
        "storing OCR without alignment."
    ]
    assert warning_logs[0].name == "app.ingestion.ocr"
    assert warning_logs[0].exc_info is not None
    assert warning_logs[0].exc_info[0] is AlignmentSourceUnsupportedError
