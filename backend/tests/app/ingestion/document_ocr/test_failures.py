from __future__ import annotations

import logging
from uuid import UUID

import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail, Settings, get_settings
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.alignment.rebuild import AlignmentRebuildInvariantError
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ocr import DocumentOcrService, OcrSourcePdfMissingError
from app.ingestion.ocr_providers.glm import GlmOcrProvider
from app.observability.pipeline import PipelineTaskOutcome
from tests.app.ingestion.document_ocr.scenarios import (
    _assert_document_status,
    _BlocklessProvider,
    _events_for_document,
    _FailingParseProvider,
    _FakeGlmRuntimeManager,
    _FakeProvider,
    _ocr_service_with,
    _parser_returning_json_result,
    _SourceContractFailingAlignmentIndexRebuilder,
)
from tests.app.observability.logging_helpers import capture_app_logger


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    return document.pipeline_generation_id


async def test_document_ocr_service_marks_document_failed_on_exception(
    session_factory,
    app_factory,
    monkeypatch,
    caplog,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    service = DocumentOcrService(
        session_factory,
        provider=_FailingParseProvider(),
        settings=get_settings().model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        ),
    )

    with capture_app_logger(caplog, logging.INFO, "app.observability.diagnostics"):
        with pytest.raises(RuntimeError, match="ocr failed"):
            await service.process_document(
                document_id,
                expected_generation_id=await _generation(session_factory, document_id),
            )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    failure = next(
        event
        for event in events
        if event.event_type == "document_pipeline.ocr.parse.failed"
    )
    assert failure.level == "error"
    assert failure.error_type == "RuntimeError"
    assert failure.error_message is None
    assert failure.duration_ms is not None
    assert failure.payload_json["stage"] == "parse"
    assert failure.payload_json["ocr_provider"] == "fake-ocr"
    assert failure.payload_json["ocr_provider_version"] == "1.0"
    parse_failure_log = next(
        record
        for record in caplog.records
        if record.getMessage().startswith("OCR parse failed. diagnostic=")
    )
    assert '"ocr_provider":"fake-ocr"' in parse_failure_log.getMessage()
    assert '"ocr_provider_version":"1.0"' in parse_failure_log.getMessage()


async def test_blockless_provider_result_fails_before_storage_and_marks_document_failed(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    provider = _BlocklessProvider()
    service = DocumentOcrService(
        session_factory,
        provider=provider,
        settings=get_settings().model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        ),
    )

    with pytest.raises(ValueError, match="at least one retained text block"):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    assert provider.ready_calls == 1
    assert provider.parse_calls == 1
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.failed
        assert artifact.ocr_markdown is None
        assert artifact.ocr_blocks_json is None

    events = await _events_for_document(session_factory, document_id)
    event_types = {event.event_type for event in events}
    assert "document_pipeline.ocr.parse.failed" in event_types
    assert "document_pipeline.ocr.storage.started" not in event_types


async def test_document_ocr_service_fails_before_runtime_for_missing_source_pdf(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=None)

    provider = _FakeProvider()
    service = DocumentOcrService(
        session_factory,
        provider=provider,
        settings=get_settings().model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        ),
    )

    with pytest.raises(
        OcrSourcePdfMissingError, match="does not have source PDF bytes"
    ):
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
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.load_source_pdf.failed" not in by_type
    assert "document_pipeline.ocr.precondition.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.precondition.failed"]
    assert failure.level == "error"
    assert failure.error_type == "OcrSourcePdfMissingError"
    assert failure.error_message is None
    assert failure.payload_json["reason"] == "missing_source_pdf"
    assert failure.payload_json["stage"] == "precondition"


async def test_document_ocr_service_skips_when_document_disappears_during_storage(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def raise_missing_document(self, *args, **kwargs):
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    monkeypatch.setattr(
        DocumentOcrService,
        "_publish_ocr_with_alignment",
        raise_missing_document,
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

    outcome = await service.process_document(
        document_id,
        expected_generation_id=await _generation(session_factory, document_id),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.ocr_pending

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.storage.started" in by_type
    assert "document_pipeline.ocr.storage.skipped" in by_type
    assert "document_pipeline.ocr.storage.failed" not in by_type
    skipped = by_type["document_pipeline.ocr.storage.skipped"]
    assert skipped.level == "info"
    assert skipped.error_type is None
    assert skipped.payload_json["missing_document"] is True
    assert skipped.payload_json["stage"] == "storage"


@pytest.mark.parametrize(
    ("failure", "expected_exception"),
    [
        pytest.param("runtime", RuntimeError, id="runtime alignment failure"),
        pytest.param(
            "invariant", AlignmentRebuildInvariantError, id="alignment invariant"
        ),
    ],
)
async def test_document_ocr_service_fails_on_unexpected_alignment_error(
    session_factory,
    app_factory,
    monkeypatch,
    failure: str,
    expected_exception: type[Exception],
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_alignment_rebuild(self, **kwargs):
        del self, kwargs
        if failure == "runtime":
            raise RuntimeError("alignment failed")
        raise AlignmentRebuildInvariantError(
            f"Alignment build for document {document_id} produced no page shards."
        )

    service = _ocr_service_with(
        monkeypatch,
        session_factory,
        alignment_rebuild=fail_alignment_rebuild,
    )

    with pytest.raises(expected_exception):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    await _assert_document_status(
        session_factory,
        document_id,
        DocumentStatus.failed,
    )


async def test_document_ocr_service_fails_on_alignment_source_contract_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexRebuilder",
        _SourceContractFailingAlignmentIndexRebuilder,
    )
    service = DocumentOcrService(
        session_factory,
        provider=_FakeProvider(),
        settings=get_settings().model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        ),
    )

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.alignment_build_or_replace.warning" not in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "AlignmentSourceOcrNotReadyError"
    assert failure.payload_json["stage"] == "storage"


@pytest.mark.parametrize(
    ("json_result", "message"),
    [
        ({"pages": []}, "OCR payload must be a list of pages"),
        (
            [[{"content": "missing required OCR block fields"}]],
            "missing keys",
        ),
    ],
)
async def test_document_ocr_service_marks_document_failed_on_invalid_ocr_payload(
    session_factory,
    app_factory,
    monkeypatch,
    json_result: object,
    message: str,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr(
        "app.ingestion.ocr_providers.glm._build_glm_ocr_parser",
        _parser_returning_json_result(json_result),
    )
    runtime_manager = _FakeGlmRuntimeManager()
    settings = get_settings()
    service = DocumentOcrService(
        session_factory,
        provider=GlmOcrProvider(settings, runtime_manager=runtime_manager),
        settings=settings,
    )

    with pytest.raises(ValueError, match=message):
        await service.process_document(
            document_id,
            expected_generation_id=await _generation(session_factory, document_id),
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.failed
        assert artifact.ocr_markdown is None
        assert artifact.ocr_blocks_json is None

    assert runtime_manager.calls == 1
