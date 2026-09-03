from __future__ import annotations

from uuid import UUID

import pytest

from app.chat.agent.tool.document_access import require_project_document
from app.chat.agent.tool.errors import ModelToolInputError


async def test_require_project_document_returns_uuid_for_linked_document(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )

    async with session_factory() as session:
        result = await require_project_document(
            session,
            project_id=project_id,
            document_id=str(document_id),
        )

    assert result == document_id


async def test_require_project_document_rejects_unlinked_document(
    app_factory,
    session_factory,
) -> None:
    _, document_id = await app_factory.create_project_with_document(title="paper.pdf")
    other_project_id = await app_factory.create_project(name="Other")

    async with session_factory() as session:
        with pytest.raises(
            ModelToolInputError,
            match="not linked to the configured project",
        ):
            await require_project_document(
                session,
                project_id=other_project_id,
                document_id=str(document_id),
            )


async def test_require_project_document_rejects_invalid_uuid(
    client,
    session_factory,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid UUID"})
    ).json()

    async with session_factory() as session:
        with pytest.raises(ModelToolInputError, match="valid UUID"):
            await require_project_document(
                session,
                project_id=UUID(project["id"]),
                document_id="not-a-uuid",
            )
