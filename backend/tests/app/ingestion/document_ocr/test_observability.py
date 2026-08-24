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
    _SuccessfulAlignmentIndexRebuilder,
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
        "app.ingestion.ocr.AlignmentIndexRebuilder",
        _SuccessfulAlignmentIndexRebuilder,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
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
    assert runtime_ready.correlation.pipeline_phase == "ocr"
    parse_succeeded = by_type["document_pipeline.ocr.parse.succeeded"]
    assert parse_succeeded.duration_ms is not None

    storage_completed = by_type["document_pipeline.ocr.storage.completed"]
    assert storage_completed.duration_ms is not None

    alignment_completed = by_type[
        "document_pipeline.ocr.alignment_build_or_replace.completed"
    ]
    assert alignment_completed.duration_ms is not None
    for logged_event in events:
        assert logged_event.correlation.document_id == document_id
        assert logged_event.correlation.pipeline_phase == "ocr"

    stage_logs = [
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
    ]
    assert stage_logs
    assert all("fake-ocr" not in record.getMessage() for record in stage_logs)
    assert all("ocr_provider" not in record.getMessage() for record in stage_logs)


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
        "app.ingestion.ocr.AlignmentIndexRebuilder",
        _SuccessfulAlignmentIndexRebuilder,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_StandardProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
    assert set(by_type) == {
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.succeeded",
        "document_pipeline.ocr.alignment_build_or_replace.completed",
        "document_pipeline.ocr.storage.completed",
    }
    assert all(event.duration_ms is not None for event in events)
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
    ]
    assert any(
        '"event":"document_pipeline.ocr.runtime_ensure.ready"' in message
        for message in messages
    )
    assert any(
        '"event":"document_pipeline.ocr.parse.succeeded"' in message
        for message in messages
    )
    assert not any('"outcome":"started"' in message for message in messages)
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
        "app.ingestion.ocr.AlignmentIndexRebuilder.rebuild_alignment_from_source",
        fail_alignment,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
        ),
    )

    with pytest.raises(RuntimeError, match="alignment failed"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
    assert "document_pipeline.ocr.alignment_build_or_replace.started" not in by_type
    failure = by_type["document_pipeline.ocr.alignment_build_or_replace.failed"]
    assert failure.duration_ms is not None
    assert failure.error_type == "RuntimeError"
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

    class _OffAlignmentIndexRebuilder(_SuccessfulAlignmentIndexRebuilder):
        async def rebuild_alignment_from_source(self, **kwargs):
            nonlocal alignment_calls
            alignment_calls += 1
            return await super().rebuild_alignment_from_source(**kwargs)

    def forbidden_optional_work(*args, **kwargs):
        del args, kwargs
        raise AssertionError("off OCR performed optional observability work")

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexRebuilder",
        _OffAlignmentIndexRebuilder,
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
            expected_generation_id=await _generation(session_factory, document_id),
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
        expected_generation_id: UUID,
    ) -> bytes:
        assert loaded_document_id == document_id
        assert isinstance(expected_generation_id, UUID)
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
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    assert provider.ready_calls == 0
    assert provider.parse_calls == 0
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
    assert "document_pipeline.ocr.precondition.failed" not in by_type
    assert "document_pipeline.ocr.load_source_pdf.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.load_source_pdf.failed"]
    assert failure.level == "error"
    assert failure.error_type == "RuntimeError"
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
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        with pytest.raises(RuntimeError, match="runtime failed"):
            await service.process_document(
                document_id,
                expected_generation_id=await _generation(session_factory, document_id),
            )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
    assert "document_pipeline.ocr.runtime_ensure.started" in by_type
    assert "document_pipeline.ocr.runtime_ensure.failed" in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.runtime_ensure.failed"]
    assert failure.error_type == "RuntimeError"
    readiness_failure_log = next(
        record
        for record in caplog.records
        if '"event":"document_pipeline.ocr.runtime_ensure.failed"'
        in record.getMessage()
    )
    assert readiness_failure_log.exc_info is None
    assert "fake-ocr" not in readiness_failure_log.getMessage()


async def test_document_ocr_service_records_storage_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def raise_storage_error(self, *args, **kwargs):
        raise RuntimeError("storage failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_publish_ocr_with_alignment",
        raise_storage_error,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
        ),
    )

    with pytest.raises(RuntimeError, match="storage failed"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_name: event for event in events}
    assert "document_pipeline.ocr.storage.started" in by_type
    assert "document_pipeline.ocr.storage.failed" in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "RuntimeError"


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
        alignment_rebuild=reject_unsupported_source,
    )
    service.settings.pipeline_diagnostic_detail = diagnostic_detail

    with capture_app_logger(caplog, logging.WARNING, "app"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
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
    assert warning.duration_ms is not None
    warning_logs = [
        record
        for record in caplog.records
        if record.name == "app.observability.diagnostics"
        and '"event":"document_pipeline.ocr.alignment_build_or_replace.warning"'
        in record.message
    ]
    assert len(warning_logs) == 1
    assert warning_logs[0].exc_info is None
    assert "fake-ocr" not in warning_logs[0].getMessage()
    assert "source geometry" not in warning_logs[0].getMessage()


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
        "app.ingestion.ocr.AlignmentIndexRebuilder.rebuild_alignment_from_source",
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
            expected_generation_id=await _generation(session_factory, document_id),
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
    assert warning_logs[0].exc_info is None
