from __future__ import annotations

import re
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.documents.enums import DocumentStatus
from app.documents.alignment_read_source import AlignmentReadSourceOcrNotReadyError
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ocr import DocumentOcrService
from app.observability.models import ObservabilityEvent
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from tests.ocr_fixtures import canonical_ocr_payload


_SOURCE_PDF_SELECT_RE = re.compile(r"\bdocument_artifacts(?:_\d+)?\.source_pdf\b")


class _FakeRuntimeManager:
    def __init__(self) -> None:
        self.calls = 0

    async def ensure_runtime_async(self) -> None:
        self.calls += 1


class _FailingRuntimeManager:
    async def ensure_runtime_async(self) -> None:
        raise RuntimeError("runtime failed")


class _FakeParseResult:
    def __init__(self, markdown_result: str, json_result: object) -> None:
        self.markdown_result = markdown_result
        self.json_result = json_result


class _SuccessfulParser:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def parse(self, path: str, save_layout_visualization: bool = False):
        assert Path(path).exists()
        assert Path(path).read_bytes() == b"%PDF-1.4 fake"
        assert save_layout_visualization is False
        return _FakeParseResult(
            markdown_result="# Parsed OCR",
            json_result=canonical_ocr_payload("Parsed OCR", index=1),
        )


class _FailingParser(_SuccessfulParser):
    def parse(self, path: str, save_layout_visualization: bool = False):
        raise RuntimeError("ocr failed")


class _SuccessfulAlignmentIndexService:
    async def rebuild_all_alignment_pages_from_source(self, **kwargs) -> bool:
        source = kwargs["source"]
        assert source.markdown_text == "# Parsed OCR"
        assert source.ocr_blocks == canonical_ocr_payload("Parsed OCR", index=1)
        assert source.source_pdf == b"%PDF-1.4 fake"
        assert kwargs["commit_on_rebuild"] is False
        return True


class _WarningAlignmentIndexService:
    async def rebuild_all_alignment_pages_from_source(self, **kwargs) -> bool:
        source = kwargs["source"]
        assert source.markdown_text == "# Parsed OCR"
        assert source.ocr_blocks == canonical_ocr_payload("Parsed OCR", index=1)
        assert source.source_pdf == b"%PDF-1.4 fake"
        assert kwargs["commit_on_rebuild"] is False
        return False


class _SourceContractFailingAlignmentIndexService:
    async def rebuild_all_alignment_pages_from_source(self, **kwargs) -> bool:
        del kwargs
        raise AlignmentReadSourceOcrNotReadyError("OCR source is not ready")


def _parser_returning_json_result(json_result: object) -> type[_SuccessfulParser]:
    class _Parser(_SuccessfulParser):
        def parse(self, path: str, save_layout_visualization: bool = False):
            assert Path(path).exists()
            assert Path(path).read_bytes() == b"%PDF-1.4 fake"
            assert save_layout_visualization is False
            return _FakeParseResult(
                markdown_result="# Parsed OCR",
                json_result=json_result,
            )

    return _Parser


async def _seed_document(session_factory, document_id: UUID) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_pending,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 fake",
            annotated_pdf=b"%PDF-1.4 annotated copy",
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def _seed_document_without_source_pdf(
    session_factory,
    document_id: UUID,
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_pending,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=None,
            annotated_pdf=b"%PDF-1.4 annotated copy",
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id
                )
            )
        ).all()


async def test_document_ocr_service_persists_results(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    runtime_manager = _FakeRuntimeManager()
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"
        assert artifact.ocr_blocks_json == canonical_ocr_payload("Parsed OCR", index=1)
        expected_source = AlignmentSourceSnapshot(
            markdown_text="# Parsed OCR",
            ocr_blocks=canonical_ocr_payload("Parsed OCR", index=1),
            source_pdf=b"%PDF-1.4 fake",
        )
        assert (
            artifact.ocr_markdown_sha256
            == expected_source.source_hashes.ocr_markdown_sha256
        )
        assert (
            artifact.ocr_blocks_sha256
            == expected_source.source_hashes.ocr_blocks_sha256
        )
        assert (
            artifact.source_pdf_sha256
            == expected_source.source_hashes.source_pdf_sha256
        )

    assert runtime_manager.calls == 1


async def test_document_ocr_service_does_not_reselect_source_pdf_during_storage(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    source_pdf_selects: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        normalized = " ".join(statement.lower().split())
        if normalized.startswith("select") and _SOURCE_PDF_SELECT_RE.search(normalized):
            source_pdf_selects.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        service = DocumentOcrService(
            session_factory,
            runtime_manager=_FakeRuntimeManager(),
        )
        await service.process_document(document_id)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(source_pdf_selects) == 1, "\n\n".join(source_pdf_selects)


async def test_document_ocr_service_records_success_stage_events(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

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
        "document_pipeline.ocr.alignment_rebuild.started",
        "document_pipeline.ocr.alignment_rebuild.completed",
    }
    assert expected_types <= set(by_type)

    runtime_ready = by_type["document_pipeline.ocr.runtime_ensure.ready"]
    assert runtime_ready.duration_ms is not None
    assert runtime_ready.pipeline_phase == "ocr"
    assert runtime_ready.payload_json["ocr_api_host"] == "127.0.0.1"
    assert runtime_ready.payload_json["ocr_api_port"] == 8080
    assert runtime_ready.payload_json["ocr_manage_container"] is True
    assert runtime_ready.payload_json["verify_generation"] is True

    parse_succeeded = by_type["document_pipeline.ocr.parse.succeeded"]
    assert parse_succeeded.duration_ms is not None
    assert parse_succeeded.payload_json["markdown_char_count"] == len("# Parsed OCR")
    assert parse_succeeded.payload_json["page_count"] == 1
    assert parse_succeeded.payload_json["block_count"] == 1

    storage_completed = by_type["document_pipeline.ocr.storage.completed"]
    assert storage_completed.duration_ms is not None
    assert storage_completed.payload_json["alignment_rebuilt"] is True

    alignment_completed = by_type["document_pipeline.ocr.alignment_rebuild.completed"]
    assert alignment_completed.duration_ms is not None
    assert alignment_completed.payload_json["alignment_rebuilt"] is True
    for logged_event in events:
        assert logged_event.document_id == document_id
        assert logged_event.celery_task_id is None
        assert logged_event.parent_request_id is None
        assert logged_event.pipeline_phase == "ocr"


async def test_document_ocr_service_clears_stale_statement_index(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)
    async with session_factory() as session:
        payload = {"statements": [{"index": 0, "statement": "Stale statement."}]}
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                payload
            ),
            ocr_markdown=artifact.ocr_markdown or "",
        )
        await session.commit()

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SuccessfulAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.rag_manifest_json is None
        statement = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert statement is None
        assert chunk is None


async def test_document_ocr_service_marks_document_failed_on_exception(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _FailingParser)
    service = DocumentOcrService(session_factory, runtime_manager=_FakeRuntimeManager())

    try:
        await service.process_document(document_id)
    except RuntimeError as exc:
        assert str(exc) == "ocr failed"
    else:
        raise AssertionError("Expected OCR failure to be re-raised.")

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
    assert failure.error_message == "ocr failed"
    assert failure.duration_ms is not None
    assert failure.payload_json["stage"] == "parse"


async def test_document_ocr_service_records_load_failure_for_missing_source_pdf(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document_without_source_pdf(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    runtime_manager = _FakeRuntimeManager()
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    with pytest.raises(ValueError, match="does not have source PDF bytes"):
        await service.process_document(document_id)

    assert runtime_manager.calls == 0
    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.load_source_pdf.failed" in by_type
    assert "document_pipeline.ocr.runtime_ensure.started" not in by_type
    assert "document_pipeline.ocr.parse.started" not in by_type
    failure = by_type["document_pipeline.ocr.load_source_pdf.failed"]
    assert failure.error_type == "ValueError"
    assert failure.payload_json["stage"] == "load_source_pdf"


async def test_document_ocr_service_skips_missing_document_without_events(
    session_factory,
) -> None:
    document_id = uuid4()

    outcome = await DocumentOcrService(session_factory).process_document(document_id)

    assert outcome == PipelineTaskOutcome.SKIPPED
    assert await _events_for_document(session_factory, document_id) == []


async def test_document_ocr_service_records_runtime_ensure_failure(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FailingRuntimeManager(),
    )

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


async def test_document_ocr_service_records_storage_failure(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    async def fail_store_ocr_success_and_rebuild_alignment(self, *args, **kwargs):
        raise RuntimeError("storage failed")

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_rebuild_alignment",
        fail_store_ocr_success_and_rebuild_alignment,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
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


async def test_document_ocr_service_records_alignment_warning_without_failing_ocr(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    class FailingProducer:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def start(self) -> None:
            return None

        async def next(self):
            raise RuntimeError("alignment failed")

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.documents.alignment._PageShardProducer",
        FailingProducer,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.ocr_ready

    events = await _events_for_document(session_factory, document_id)
    warning = next(
        event
        for event in events
        if event.event_type == "document_pipeline.ocr.alignment_rebuild.warning"
    )
    assert warning.level == "warning"
    assert warning.error_type == "RuntimeError"
    assert warning.error_message == "alignment failed"
    assert warning.duration_ms is not None
    assert warning.payload_json["alignment_rebuilt"] is False


async def test_document_ocr_service_records_alignment_warning_when_no_pages_rebuilt(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _WarningAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    await service.process_document(document_id)

    events = await _events_for_document(session_factory, document_id)
    warning = next(
        event
        for event in events
        if event.event_type == "document_pipeline.ocr.alignment_rebuild.warning"
    )
    assert warning.level == "warning"
    assert warning.error_type is None
    assert warning.payload_json["alignment_rebuilt"] is False


async def test_document_ocr_service_fails_on_alignment_source_contract_error(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SourceContractFailingAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed

    events = await _events_for_document(session_factory, document_id)
    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.ocr.alignment_rebuild.warning" not in by_type
    failure = by_type["document_pipeline.ocr.storage.failed"]
    assert failure.error_type == "AlignmentReadSourceOcrNotReadyError"
    assert failure.payload_json["stage"] == "storage"


async def test_document_ocr_service_db_logging_failure_does_not_break_ocr(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    async def fail_record_event(self, **kwargs):
        raise RuntimeError("db logging failed")

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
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
        runtime_manager=_FakeRuntimeManager(),
    )

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"


@pytest.mark.parametrize(
    ("json_result", "message"),
    [
        ({"pages": []}, "OCR payload must be a list of pages"),
        (
            [[{"content": "missing required GLM-OCR block fields"}]],
            "missing keys",
        ),
    ],
)
async def test_document_ocr_service_marks_document_failed_on_invalid_ocr_payload(
    session_factory,
    monkeypatch,
    json_result: object,
    message: str,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr(
        "app.ingestion.ocr.GlmOcr",
        _parser_returning_json_result(json_result),
    )
    runtime_manager = _FakeRuntimeManager()
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    with pytest.raises(ValueError, match=message):
        await service.process_document(document_id)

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
