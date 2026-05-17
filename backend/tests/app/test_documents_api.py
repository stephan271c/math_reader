from __future__ import annotations

import threading
from uuid import UUID

from sqlalchemy import select

from app.documents.models import Document, DocumentArtifact
from app.documents.enums import DocumentStatus
from doc_processing.selection.alignment import SELECTION_ALIGNMENT_VERSION


async def test_upload_persists_document_and_artifact(
    client, session_factory, pdf_bytes: bytes
) -> None:
    enqueued: list[tuple[str, dict | None]] = []
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: enqueued.append(
            (str(document_id), extraction_config)
        )
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={
                "title": "Paper Title",
                "extraction_api_key": "test-key",
                "extraction_model": "openrouter/owl-alpha",
                "extraction_base_url": "https://openrouter.ai/api/v1",
                "extraction_chunk_limit": "10000",
            },
        )
        assert response.status_code == 201
        document = response.json()
        assert document["title"] == "Paper Title"
        assert document["status"] == "ocr_pending"
        assert project["id"] in document["project_ids"]
        assert enqueued == [
            (
                document["id"],
                {
                    "api_key": "test-key",
                    "model": "openrouter/owl-alpha",
                    "base_url": "https://openrouter.ai/api/v1",
                    "chunk_limit": 10000,
                },
            )
        ]

        async with session_factory() as session:
            artifact = await session.scalar(
                select(DocumentArtifact).where(
                    DocumentArtifact.document_id == UUID(document["id"])
                )
            )
            assert artifact is not None
            assert artifact.source_pdf == pdf_bytes
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_upload_without_extraction_settings_enqueues_ocr_only(
    client, pdf_bytes: bytes
) -> None:
    enqueued: list[tuple[str, dict | None]] = []
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: enqueued.append(
            (str(document_id), extraction_config)
        )
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={
                "title": "Paper Title",
                "extraction_api_key": " ",
                "extraction_model": "",
                "extraction_base_url": "",
            },
        )
        assert response.status_code == 201
        document = response.json()
        assert document["status"] == "ocr_pending"
        assert enqueued == [(document["id"], None)]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_upload_with_partial_extraction_settings_returns_422(
    client, pdf_bytes: bytes
) -> None:
    enqueued: list[tuple[str, dict | None]] = []
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: enqueued.append(
            (str(document_id), extraction_config)
        )
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={
                "extraction_api_key": "test-key",
                "extraction_model": "test-model",
                "extraction_base_url": "",
                "extraction_chunk_limit": "10000",
            },
        )
        assert response.status_code == 422
        assert "base_url" in response.text
        assert enqueued == []
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_upload_reports_enqueue_failure_after_saving_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr

    def fail_enqueue(document_id, extraction_config=None) -> None:
        raise ConnectionError("Redis is unavailable.")

    document_ingest_module.enqueue_document_ocr = fail_enqueue
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 201
        uploaded_document = response.json()
        assert uploaded_document["status"] == "failed"
        assert project["id"] in uploaded_document["project_ids"]

        async with session_factory() as session:
            document = await session.scalar(
                select(Document).where(Document.original_filename == "paper.pdf")
            )
            assert document is not None
            assert document.status == DocumentStatus.failed
            artifact = await session.scalar(
                select(DocumentArtifact).where(
                    DocumentArtifact.document_id == document.id
                )
            )
            assert artifact is not None
            assert artifact.source_pdf == pdf_bytes
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_retry_document_ocr_reports_enqueue_failure(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: None
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        document = upload.json()

        def fail_enqueue(document_id, extraction_config=None) -> None:
            raise ConnectionError("Redis is unavailable.")

        document_ingest_module.enqueue_document_ocr = fail_enqueue

        response = await client.post(f"/api/v1/documents/{document['id']}/ocr/retry")
        assert response.status_code == 503
        assert "was saved, but OCR could not be queued" in response.json()["detail"]

        async with session_factory() as session:
            stored = await session.get(Document, UUID(document["id"]))
            assert stored is not None
            assert stored.status == DocumentStatus.failed
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_retry_document_ocr_requeues_failed_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    enqueued: list[tuple[str, dict | None]] = []
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: enqueued.append(
            (str(document_id), extraction_config)
        )
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        document = upload.json()
        enqueued.clear()

        async with session_factory() as session:
            stored = await session.get(Document, UUID(document["id"]))
            assert stored is not None
            stored.status = DocumentStatus.failed
            await session.commit()

        extraction_config = {
            "api_key": "retry-key",
            "model": "openrouter/owl-alpha",
            "base_url": "https://openrouter.ai/api/v1",
            "chunk_limit": 10000,
        }
        response = await client.post(
            f"/api/v1/documents/{document['id']}/ocr/retry",
            json=extraction_config,
        )
        assert response.status_code == 200
        assert response.json()["status"] == "ocr_pending"
        assert enqueued == [(document["id"], extraction_config)]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_retry_document_ocr_with_partial_extraction_settings_returns_422(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    enqueued: list[tuple[str, dict | None]] = []
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: enqueued.append(
            (str(document_id), extraction_config)
        )
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        document = upload.json()
        enqueued.clear()

        async with session_factory() as session:
            stored = await session.get(Document, UUID(document["id"]))
            assert stored is not None
            stored.status = DocumentStatus.failed
            await session.commit()

        response = await client.post(
            f"/api/v1/documents/{document['id']}/ocr/retry",
            json={
                "api_key": "retry-key",
                "model": "openrouter/owl-alpha",
            },
        )
        assert response.status_code == 422
        assert "base_url" in response.text
        assert enqueued == []
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_retry_document_ocr_enqueues_off_event_loop_thread(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    enqueued: list[str] = []
    enqueue_thread_ids: list[int] = []
    event_loop_thread_id = threading.get_ident()

    def record_enqueue(document_id, extraction_config=None) -> None:
        enqueue_thread_ids.append(threading.get_ident())
        enqueued.append(str(document_id))

    document_ingest_module.enqueue_document_ocr = record_enqueue
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        document = upload.json()
        enqueued.clear()
        enqueue_thread_ids.clear()

        async with session_factory() as session:
            stored = await session.get(Document, UUID(document["id"]))
            assert stored is not None
            stored.status = DocumentStatus.failed
            await session.commit()

        response = await client.post(f"/api/v1/documents/{document['id']}/ocr/retry")
        assert response.status_code == 200
        assert response.json()["status"] == "ocr_pending"
        assert enqueued == [document["id"]]
        assert enqueue_thread_ids
        assert all(
            thread_id != event_loop_thread_id for thread_id in enqueue_thread_ids
        )
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_retry_document_ocr_returns_404_when_pdf_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Broken Document",
            original_filename="broken.pdf",
            content_type="application/pdf",
            file_size=0,
            checksum_sha256="0" * 64,
            status=DocumentStatus.failed,
        )
        session.add(document)
        await session.commit()
        await session.refresh(document)
        document_id = document.id

    response = await client.post(f"/api/v1/documents/{document_id}/ocr/retry")
    assert response.status_code == 404
    assert response.json()["detail"] == "Document PDF not found."


async def test_link_existing_document_into_new_project(
    client, pdf_bytes: bytes
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: None
    )
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        document = upload.json()

        link_response = await client.post(
            f"/api/v1/projects/{second_project['id']}/documents/link-existing",
            json={"document_ids": [document["id"]]},
        )
        assert link_response.status_code == 200
        assert link_response.json()[0]["id"] == document["id"]

        second_project_docs = await client.get(
            f"/api/v1/projects/{second_project['id']}/documents"
        )
        assert second_project_docs.status_code == 200
        assert [item["id"] for item in second_project_docs.json()] == [document["id"]]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_remove_project_document_unlinks_only_from_target_project(
    client, pdf_bytes: bytes
) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: None
    )
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        document = upload.json()

        link_response = await client.post(
            f"/api/v1/projects/{second_project['id']}/documents/link-existing",
            json={"document_ids": [document["id"]]},
        )
        assert link_response.status_code == 200

        remove_response = await client.delete(
            f"/api/v1/projects/{first_project['id']}/documents/{document['id']}"
        )
        assert remove_response.status_code == 204

        first_project_docs = await client.get(
            f"/api/v1/projects/{first_project['id']}/documents"
        )
        assert first_project_docs.status_code == 200
        assert first_project_docs.json() == []

        second_project_docs = await client.get(
            f"/api/v1/projects/{second_project['id']}/documents"
        )
        assert second_project_docs.status_code == 200
        assert [item["id"] for item in second_project_docs.json()] == [document["id"]]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_get_document_pdf_returns_source_bytes(client, pdf_bytes: bytes) -> None:
    import app.ingestion.ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = (
        lambda document_id, extraction_config=None: None
    )
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        document = upload.json()

        response = await client.get(f"/api/v1/documents/{document['id']}/pdf")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert "inline; filename=" in response.headers["content-disposition"]
        assert response.content == pdf_bytes
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_get_document_pdf_returns_404_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Broken Document",
            original_filename="broken.pdf",
            content_type="application/pdf",
            file_size=0,
            checksum_sha256="0" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add(document)
        await session.commit()
        await session.refresh(document)
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 404
    assert response.json()["detail"] == "Document PDF not found."


async def test_selection_resolve_rebuilds_stale_alignment_once(
    client,
    session_factory,
) -> None:
    import app.alignment.service as alignment_service_module

    async with session_factory() as session:
        document = Document(
            title="Ready Document",
            original_filename="ready.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json={"pages": []},
            selection_alignment_json={"version": 2, "source_hashes": {}},
        )
        session.add(artifact)
        await session.commit()
        document_id = document.id

    calls: list[str] = []
    original_builder = alignment_service_module.build_selection_alignment_index

    def fake_builder(**kwargs):
        calls.append(kwargs["document_id"])
        return {
            "version": SELECTION_ALIGNMENT_VERSION,
            "source_hashes": {},
            "lines": [
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 2,
                    "line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                    "text": "Mapped raw.",
                    "markdown_fragments": [
                        {
                            "text": "Mapped markdown.",
                            "markdown_offsets": {"start": 0, "end": 16},
                            "sentence_indices": [0],
                        }
                    ],
                }
            ],
        }

    alignment_service_module.build_selection_alignment_index = fake_builder
    try:
        response = await client.post(
            f"/api/v1/documents/{document_id}/selection/resolve",
            json={
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                    }
                ],
                "text": "Mapped raw.",
            },
        )
    finally:
        alignment_service_module.build_selection_alignment_index = original_builder

    assert response.status_code == 200
    payload = response.json()
    assert payload["text"] == "Mapped markdown."
    assert payload["resolution_method"] == "selection_alignment"
    assert calls == [str(document_id)]

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.selection_alignment_json is not None
        assert (
            artifact.selection_alignment_json["version"] == SELECTION_ALIGNMENT_VERSION
        )
