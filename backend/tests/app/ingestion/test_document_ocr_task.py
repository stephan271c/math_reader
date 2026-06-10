from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from app.document_pipeline.state import DocumentPipelineStateService
from app.document_pipeline.dispatch import enqueue_document_ocr
from app.document_pipeline.tasks import process_document_ocr_task
from app.documents.models import Document
from app.documents.enums import DocumentStatus
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
import app.observability.pipeline as pipeline


def _patch_task_session_factory_context(monkeypatch, session_factory) -> None:
    @asynccontextmanager
    async def fake_context():
        yield session_factory

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context",
        fake_context,
    )


def test_enqueue_document_ocr_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers

    monkeypatch.setattr(process_document_ocr_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        pipeline, "record_enqueued_pipeline_task", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    dispatch = enqueue_document_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id=None,
    )

    assert captured["args"] == [str(document_id), extraction_config_reference]
    assert "test-key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}
    assert isinstance(dispatch, pipeline.EnqueuedPipelineTask)
    assert dispatch.pipeline_phase == "ocr"


def test_process_document_ocr_task_invokes_service_and_enqueues_statements(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    session_factory = object()
    _patch_task_session_factory_context(monkeypatch, session_factory)

    class _FakeService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            captured["session_factory"] = session_factory
            captured["settings"] = settings
            captured["runtime_manager"] = runtime_manager

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            captured["document_id"] = document_id

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)

    async def fake_enqueue_document_statements(
        document_id, extraction_config_reference, *, parent_request_id
    ) -> None:
        captured.update(
            {
                "enqueued_document_id": document_id,
                "extraction_config_reference": extraction_config_reference,
                "parent_request_id": parent_request_id,
            }
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_statements",
        fake_enqueue_document_statements,
    )

    document_id = uuid4()
    extraction_config_reference = ExtractionConfigReference.environment().to_task_arg()
    process_document_ocr_task.run(str(document_id), extraction_config_reference)

    assert captured["document_id"] == document_id
    assert captured["enqueued_document_id"] == str(document_id)
    assert captured["extraction_config_reference"] == extraction_config_reference
    assert captured["parent_request_id"] is None


def test_process_document_ocr_task_skips_statements_without_config(monkeypatch) -> None:
    captured: dict[str, object] = {"enqueued": False}
    _patch_task_session_factory_context(monkeypatch, object())

    class _FakeService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            pass

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            captured["document_id"] = document_id

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)

    async def fake_enqueue_document_statements(
        document_id, extraction_config_reference, *, parent_request_id
    ) -> None:
        captured.update({"enqueued": True})

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_statements",
        fake_enqueue_document_statements,
    )

    document_id = uuid4()
    process_document_ocr_task.run(str(document_id), None)

    assert captured["document_id"] == document_id
    assert captured["enqueued"] is False


def test_process_document_ocr_task_does_not_enqueue_statements_on_failure(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {"enqueued": False}
    _patch_task_session_factory_context(monkeypatch, object())

    class _FailingService:
        def __init__(self, session_factory, *, settings, runtime_manager) -> None:
            pass

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            raise RuntimeError("ocr failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentOcrService", _FailingService
    )

    async def fake_enqueue_document_statements(
        document_id, extraction_config_reference, *, parent_request_id
    ) -> None:
        captured.update({"enqueued": True})

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_statements",
        fake_enqueue_document_statements,
    )

    try:
        process_document_ocr_task.run(str(uuid4()), None)
    except RuntimeError as exc:
        assert str(exc) == "ocr failed"
    else:
        raise AssertionError("Expected OCR failure to be re-raised.")

    assert captured["enqueued"] is False


def test_process_document_ocr_task_marks_statement_failed_when_enqueue_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()

    async def seed_document() -> None:
        async with session_factory() as session:
            session.add(
                Document(
                    id=document_id,
                    title="Doc",
                    original_filename="doc.pdf",
                    content_type="application/pdf",
                    file_size=15,
                    checksum_sha256="a" * 64,
                    status=DocumentStatus.ocr_pending,
                )
            )
            session.add(
                ExtractionPipelineConfigRecord(
                    id=extraction_config_id,
                    document_id=document_id,
                    source="request",
                    api_key="request-key",
                    model="request-model",
                    provider="openrouter",
                    base_url="https://request.test/v1",
                    chunk_limit=10000,
                    expires_at=datetime.now(UTC) + timedelta(hours=1),
                )
            )
            await session.commit()

    extraction_config_id = uuid4()
    asyncio.run(seed_document())

    class _FakeService:
        def __init__(self, session_factory_arg, *, settings, runtime_manager) -> None:
            self.session_factory = session_factory_arg

        async def process_document(self, document_id: UUID, *, correlation) -> None:
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id, DocumentStatus.ocr_ready
                )
                await session.commit()

    async def fail_enqueue(
        document_id, extraction_config_reference, *, parent_request_id
    ) -> None:
        raise ConnectionError("Redis is unavailable.")

    _patch_task_session_factory_context(monkeypatch, session_factory)
    monkeypatch.setattr("app.document_pipeline.tasks.DocumentOcrService", _FakeService)
    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_statements",
        fail_enqueue,
    )

    try:
        process_document_ocr_task.run(
            str(document_id),
            ExtractionConfigReference.database(extraction_config_id).to_task_arg(),
        )
    except ConnectionError as exc:
        assert str(exc) == "Redis is unavailable."
    else:
        raise AssertionError("Expected enqueue failure to be re-raised.")

    async def assert_status() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            assert document.status == DocumentStatus.statement_failed
            record = await session.get(
                ExtractionPipelineConfigRecord,
                extraction_config_id,
            )
            assert record is not None

    asyncio.run(assert_status())
