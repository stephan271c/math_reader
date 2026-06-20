from __future__ import annotations

from uuid import UUID

import pytest

from app.chat.agent.tool.document_access import require_project_document


async def test_require_project_document_returns_uuid_for_linked_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Document Access"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()

    async with session_factory() as session:
        result = await require_project_document(
            session,
            project_id=UUID(project["id"]),
            document_id=document["id"],
        )

    assert result == UUID(document["id"])


async def test_require_project_document_rejects_unlinked_document(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    linked_project = (
        await client.post("/api/v1/projects", json={"name": "Linked"})
    ).json()
    other_project = (
        await client.post("/api/v1/projects", json={"name": "Other"})
    ).json()
    document = (
        await client.post(
            f"/api/v1/projects/{linked_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()

    async with session_factory() as session:
        with pytest.raises(ValueError, match="not linked to the configured project"):
            await require_project_document(
                session,
                project_id=UUID(other_project["id"]),
                document_id=document["id"],
            )


async def test_require_project_document_rejects_invalid_uuid(
    client,
    session_factory,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid UUID"})
    ).json()

    async with session_factory() as session:
        with pytest.raises(ValueError):
            await require_project_document(
                session,
                project_id=UUID(project["id"]),
                document_id="not-a-uuid",
            )
