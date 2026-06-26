from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus
from app.documents.alignment.service import (
    AlignmentBuildOrReplaceResult,
    AlignmentIndexService,
    AlignmentInvariantError,
)
from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ocr import (
    DocumentOcrService,
    OcrSourcePdfMissingError,
    _OcrParseResult,
)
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
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        source = kwargs["source"]
        assert source.markdown_text == "# Parsed OCR"
        assert source.ocr_blocks == canonical_ocr_payload("Parsed OCR", index=1)
        assert source.source_pdf == b"%PDF-1.4 fake"
        assert kwargs["commit_on_success"] is False
        return AlignmentBuildOrReplaceResult(cache_replaced=True, page_count=1)


class _SourceContractFailingAlignmentIndexService:
    async def build_or_replace_all_alignment_pages_from_source(
        self, **kwargs
    ) -> AlignmentBuildOrReplaceResult:
        del kwargs
        raise AlignmentSourceOcrNotReadyError("OCR source is not ready")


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


def test_ocr_parse_result_rejects_empty_markdown() -> None:
    with pytest.raises(ValueError, match="OCR markdown output was empty."):
        _OcrParseResult(
            markdown=" \n\t",
            blocks=canonical_ocr_payload("Parsed OCR", index=1),
        )


def test_ocr_parse_result_exposes_summary_payload() -> None:
    parse_result = _OcrParseResult(
        markdown="# Parsed OCR",
        blocks=canonical_ocr_payload("Parsed OCR", index=1),
    )

    assert parse_result.summary_payload() == {
        "markdown_char_count": len("# Parsed OCR"),
        "page_count": 1,
        "block_count": 1,
    }


def test_run_ocr_returns_parse_result_after_sanitizing_outputs(
    monkeypatch,
    tmp_path,
) -> None:
    class _Parser(_SuccessfulParser):
        def parse(self, path: str, save_layout_visualization: bool = False):
            assert Path(path).exists()
            assert Path(path).read_bytes() == b"%PDF-1.4 fake"
            assert save_layout_visualization is False
            return _FakeParseResult(
                markdown_result="# Parsed \x00OCR",
                json_result=canonical_ocr_payload("Parsed \x00OCR", index=1),
            )

    input_pdf_path = tmp_path / "source.pdf"
    input_pdf_path.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _Parser)
    service = DocumentOcrService(object(), runtime_manager=_FakeRuntimeManager())

    result = service._run_ocr(input_pdf_path)

    assert isinstance(result, _OcrParseResult)
    assert result.markdown == "# Parsed OCR"
    assert result.blocks == canonical_ocr_payload("Parsed OCR", index=1)


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id
                )
            )
        ).all()


async def _event_by_type(session_factory, document_id: UUID, event_type: str):
    events = await _events_for_document(session_factory, document_id)
    return next(event for event in events if event.event_type == event_type)


async def _assert_document_status(
    session_factory,
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == status


def _ocr_service_with(
    monkeypatch,
    session_factory,
    *,
    parser,
    alignment_build_or_replace=None,
    runtime_manager=None,
) -> DocumentOcrService:
    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", parser)
    if alignment_build_or_replace is not None:
        monkeypatch.setattr(
            AlignmentIndexService,
            "build_or_replace_all_alignment_pages_from_source",
            alignment_build_or_replace,
        )
    return DocumentOcrService(
        session_factory,
        runtime_manager=runtime_manager or _FakeRuntimeManager(),
    )


def _payload_subset(
    payload_json: dict[str, Any],
    expected_payload: dict[str, Any],
) -> bool:
    return {key: payload_json[key] for key in expected_payload} == expected_payload


async def test_document_ocr_service_persists_results(
    session_factory, app_factory, monkeypatch
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
    assert runtime_ready.payload_json["verify_generation"] is True

    expected_summary_payload = {
        "markdown_char_count": len("# Parsed OCR"),
        "page_count": 1,
        "block_count": 1,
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


async def test_document_ocr_service_clears_stale_statement_index(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    async with session_factory() as session:
        payload = {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": "Stale statement.",
                }
            ]
        }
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
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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


async def test_document_ocr_service_fails_before_runtime_for_missing_source_pdf(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document(source_pdf=None)

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    runtime_manager = _FakeRuntimeManager()
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    with pytest.raises(
        OcrSourcePdfMissingError, match="does not have source PDF bytes"
    ):
        await service.process_document(document_id)

    assert runtime_manager.calls == 0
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
    assert failure.error_message is not None
    assert "does not have source PDF bytes" in failure.error_message
    assert failure.payload_json["reason"] == "missing_source_pdf"
    assert failure.payload_json["stage"] == "precondition"
    assert failure.payload_json["status"] == "failed"


async def test_document_ocr_service_records_load_failure_for_unexpected_source_pdf_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()
    runtime_manager = _FakeRuntimeManager()

    async def fail_load_source_pdf(self, loaded_document_id: UUID) -> bytes:
        assert loaded_document_id == document_id
        raise RuntimeError("load failed")

    monkeypatch.setattr(
        DocumentOcrService,
        "_load_source_pdf",
        fail_load_source_pdf,
    )
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    with pytest.raises(RuntimeError, match="load failed"):
        await service.process_document(document_id)

    assert runtime_manager.calls == 0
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


async def test_document_ocr_service_skips_missing_document_without_events(
    session_factory,
) -> None:
    document_id = uuid4()

    outcome = await DocumentOcrService(session_factory).process_document(document_id)

    assert outcome == PipelineTaskOutcome.SKIPPED
    assert await _events_for_document(session_factory, document_id) == []


async def test_document_ocr_service_records_runtime_ensure_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_store_ocr_success_and_build_or_replace_alignment_pages(
        self, *args, **kwargs
    ):
        raise RuntimeError("storage failed")

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_build_or_replace_alignment_pages",
        fail_store_ocr_success_and_build_or_replace_alignment_pages,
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


async def test_document_ocr_service_skips_when_document_disappears_during_storage(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    async def missing_store_ocr_success_and_build_or_replace_alignment_pages(
        self, *args, **kwargs
    ):
        raise DocumentPipelineDocumentMissing(f"Document {document_id} was not found.")

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        DocumentOcrService,
        "_store_ocr_success_and_build_or_replace_alignment_pages",
        missing_store_ocr_success_and_build_or_replace_alignment_pages,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    outcome = await service.process_document(document_id)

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
    assert skipped.payload_json["status"] == "skipped"


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("runtime", id="runtime alignment failure is warning"),
        pytest.param("zero_page", id="zero-page alignment invariant is warning"),
    ],
)
async def test_document_ocr_service_records_alignment_warning_without_failing_ocr(
    session_factory,
    app_factory,
    monkeypatch,
    failure: str,
) -> None:
    """Alignment warnings catch fatal OCR regressions and lost error metadata."""
    document_id = await app_factory.create_ocr_pending_document()

    async def fail_build_or_replace_alignment_pages_from_source(self, **kwargs):
        del self, kwargs
        if failure == "runtime":
            raise RuntimeError("alignment failed")
        raise AlignmentInvariantError(
            f"Alignment build for document {document_id} produced no page shards."
        )

    service = _ocr_service_with(
        monkeypatch,
        session_factory,
        parser=_SuccessfulParser,
        alignment_build_or_replace=fail_build_or_replace_alignment_pages_from_source,
    )

    await service.process_document(document_id)

    await _assert_document_status(
        session_factory,
        document_id,
        DocumentStatus.ocr_ready,
    )
    warning = await _event_by_type(
        session_factory,
        document_id,
        "document_pipeline.ocr.alignment_build_or_replace.warning",
    )
    expected_error_type = (
        "RuntimeError" if failure == "runtime" else "AlignmentInvariantError"
    )
    expected_message = (
        "alignment failed"
        if failure == "runtime"
        else f"Alignment build for document {document_id} produced no page shards."
    )
    assert warning.level == "warning"
    assert warning.error_type == expected_error_type
    assert warning.error_message == expected_message
    assert warning.duration_ms is not None
    assert warning.payload_json["alignment_pages_built_or_replaced"] is False


async def test_document_ocr_service_fails_on_alignment_source_contract_error(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

    monkeypatch.setattr("app.ingestion.ocr.GlmOcr", _SuccessfulParser)
    monkeypatch.setattr(
        "app.ingestion.ocr.AlignmentIndexService",
        _SourceContractFailingAlignmentIndexService,
    )
    service = DocumentOcrService(
        session_factory,
        runtime_manager=_FakeRuntimeManager(),
    )

    with pytest.raises(AlignmentSourceOcrNotReadyError):
        await service.process_document(document_id)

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


async def test_document_ocr_service_db_logging_failure_does_not_break_ocr(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
    app_factory,
    monkeypatch,
    json_result: object,
    message: str,
) -> None:
    document_id = await app_factory.create_ocr_pending_document()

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
