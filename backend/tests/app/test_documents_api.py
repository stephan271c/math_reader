from __future__ import annotations

from uuid import UUID

from sqlalchemy import select

from app.models.document import DocumentArtifact


async def test_upload_persists_document_and_artifact(client, session_factory, pdf_bytes: bytes) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Project A", "description": None})
    ).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Paper Title"},
    )
    assert response.status_code == 201
    document = response.json()
    assert document["title"] == "Paper Title"
    assert document["status"] == "uploaded"
    assert project["id"] in document["project_ids"]

    async with session_factory() as session:
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == UUID(document["id"]))
        )
        assert artifact is not None
        assert artifact.source_pdf == pdf_bytes


async def test_link_existing_document_into_new_project(client, pdf_bytes: bytes) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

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


async def test_remove_project_document_unlinks_only_from_target_project(client, pdf_bytes: bytes) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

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
