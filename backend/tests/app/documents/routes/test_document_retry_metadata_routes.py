from __future__ import annotations

from uuid import uuid4

from celery.exceptions import OperationalError

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentSearchMetadata
from tests.app.extraction_reference_fixtures import emergency_extraction_reference


REFERENCE = emergency_extraction_reference(chunk_limit=7777).to_task_arg()


async def test_metadata_retry_preserves_pipeline_and_reuses_captured_reference(
    client,
    app_factory,
    session_factory,
    captured_document_tasks,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        document.statement_extraction_config_reference_json = REFERENCE
        await session.commit()
    captured_document_tasks.metadata_failure = OperationalError("broker down")
    failed = await client.post(f"/api/v1/documents/{document_id}/metadata/retry")
    assert failed.status_code == 503
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        metadata = await session.get(DocumentSearchMetadata, document_id)
        assert document.status == DocumentStatus.ocr_ready
        assert metadata.status == "failed"
        # Statement completion clears its temporary reference. Metadata retains
        # the original selection independently for this subsequent retry.
        document.statement_extraction_config_reference_json = None
        await session.commit()
    captured_document_tasks.metadata_failure = None
    response = await client.post(f"/api/v1/documents/{document_id}/metadata/retry")
    assert response.status_code == 202
    assert response.content == b""
    repeat = await client.post(f"/api/v1/documents/{document_id}/metadata/retry")
    assert repeat.status_code == 202
    assert len(captured_document_tasks.metadata_calls) == 1
    assert (
        captured_document_tasks.metadata_calls[0].extraction_config_reference
        == REFERENCE
    )
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_calls == []
    assert captured_document_tasks.rag_calls == []


async def test_metadata_retry_reports_missing_document_and_configuration(
    client,
    app_factory,
) -> None:
    missing = await client.post(f"/api/v1/documents/{uuid4()}/metadata/retry")
    assert missing.status_code == 404
    document_id = await app_factory.create_ocr_ready_document()
    unconfigured = await client.post(f"/api/v1/documents/{document_id}/metadata/retry")
    assert unconfigured.status_code == 409
    assert unconfigured.json()["error"]["code"] == "document_metadata_retry_not_allowed"
