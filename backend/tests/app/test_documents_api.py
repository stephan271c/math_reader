from __future__ import annotations

from uuid import UUID

from sqlalchemy import select

from app.models.document import Document, DocumentArtifact
from app.models.enums import DocumentStatus


async def test_upload_persists_document_and_artifact(client, session_factory, pdf_bytes: bytes) -> None:
    enqueued: list[str] = []
    import app.services.document_ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = lambda document_id: enqueued.append(str(document_id))
    project = (
        await client.post("/api/v1/projects", json={"name": "Project A", "description": None})
    ).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Paper Title"},
        )
        assert response.status_code == 201
        document = response.json()
        assert document["title"] == "Paper Title"
        assert document["status"] == "ocr_pending"
        assert project["id"] in document["project_ids"]
        assert enqueued == [document["id"]]

        async with session_factory() as session:
            artifact = await session.scalar(
                select(DocumentArtifact).where(DocumentArtifact.document_id == UUID(document["id"]))
            )
            assert artifact is not None
            assert artifact.source_pdf == pdf_bytes
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_link_existing_document_into_new_project(client, pdf_bytes: bytes) -> None:
    import app.services.document_ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = lambda document_id: None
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

        second_project_docs = await client.get(f"/api/v1/projects/{second_project['id']}/documents")
        assert second_project_docs.status_code == 200
        assert [item["id"] for item in second_project_docs.json()] == [document["id"]]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_remove_project_document_unlinks_only_from_target_project(client, pdf_bytes: bytes) -> None:
    import app.services.document_ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = lambda document_id: None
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

        first_project_docs = await client.get(f"/api/v1/projects/{first_project['id']}/documents")
        assert first_project_docs.status_code == 200
        assert first_project_docs.json() == []

        second_project_docs = await client.get(f"/api/v1/projects/{second_project['id']}/documents")
        assert second_project_docs.status_code == 200
        assert [item["id"] for item in second_project_docs.json()] == [document["id"]]
    finally:
        document_ingest_module.enqueue_document_ocr = original_enqueue


async def test_get_document_pdf_returns_source_bytes(client, pdf_bytes: bytes) -> None:
    import app.services.document_ingest as document_ingest_module

    original_enqueue = document_ingest_module.enqueue_document_ocr
    document_ingest_module.enqueue_document_ocr = lambda document_id: None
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
