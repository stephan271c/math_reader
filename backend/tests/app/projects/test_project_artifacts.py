"""Durable generated notes share project identity without owning chat state."""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.chat.models import ChatThread
from app.projects.artifacts import ProjectArtifactService, validate_artifact_filename
from app.projects.exceptions import (
    InvalidProjectArtifactError,
    ProjectArtifactEditError,
    ProjectArtifactNotFoundError,
    ProjectNotFoundError,
)
from app.projects.models import Project, ProjectMarkdownArtifact
from tests.app.chat_streaming_helpers import _create_chat_thread


async def test_artifact_overwrite_edit_and_reopen_keep_identity(
    session_factory,
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Shared notes"))
    service = ProjectArtifactService(session_factory)
    created = await service.write_file(
        project_id, "notes.md", "# Notes\nInitial text", title="Working notes"
    )
    overwritten = await service.write_file(
        project_id, "notes.md", "# Notes\nSecond text\nText to remove."
    )
    edited = await service.edit_file(
        project_id, "notes.md", "Second text", "Revised text"
    )
    await service.edit_file(project_id, "notes.md", "\nText to remove.", "")
    reopened = await ProjectArtifactService(session_factory).read(
        project_id, created.id
    )

    assert created.id == overwritten.id == edited.id == reopened.id
    assert created.created_at == overwritten.created_at == reopened.created_at
    assert overwritten.updated_at > created.updated_at
    assert reopened.updated_at > overwritten.updated_at
    assert reopened.title == "Working notes"
    assert reopened.filename == "notes.md"
    assert reopened.content == "# Notes\nRevised text"
    assert (await service.read_by_filename(project_id, "notes.md")).id == created.id
    renamed = await service.write_file(project_id, "notes.md", "", title="Empty note")
    assert renamed.id == created.id
    assert renamed.title == "Empty note"
    assert renamed.content == ""


async def test_artifacts_are_scoped_by_project_in_service_and_api(
    session_factory, client
) -> None:
    first_id, second_id = uuid4(), uuid4()
    async with session_factory.begin() as session:
        session.add_all(
            [
                Project(id=first_id, name="First notes"),
                Project(id=second_id, name="Second notes"),
            ]
        )
    service = ProjectArtifactService(session_factory)
    first = await service.write_file(first_id, "notes.md", "First project")
    second = await service.write_file(second_id, "notes.md", "Second project")
    assert first.id != second.id
    assert (
        await service.read_by_filename(second_id, "notes.md")
    ).content == "Second project"
    with pytest.raises(ProjectArtifactNotFoundError):
        await service.read(second_id, first.id)
    with pytest.raises(ProjectNotFoundError):
        await service.write_file(uuid4(), "notes.md", "Missing project")
    assert [item.id for item in (await service.list(first_id)).items] == [first.id]
    response = await client.get(f"/api/v1/projects/{first_id}/artifacts/{first.id}")
    assert response.status_code == 200
    assert response.json()["content"] == "First project"
    assert response.json()["project_id"] == str(first_id)
    assert (
        await client.get(f"/api/v1/projects/{second_id}/artifacts/{first.id}")
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/projects/{uuid4()}/artifacts")
    ).status_code == 404


async def test_artifact_api_renames_titles_and_removes_only_the_scoped_artifact(
    session_factory, client
) -> None:
    first_id, second_id = uuid4(), uuid4()
    async with session_factory.begin() as session:
        session.add_all(
            [
                Project(id=first_id, name="Editable notes"),
                Project(id=second_id, name="Other notes"),
            ]
        )
    service = ProjectArtifactService(session_factory)
    first = await service.write_file(first_id, "notes.md", "Keep this content")
    second = await service.write_file(second_id, "notes.md", "Other content")

    rename = await client.patch(
        f"/api/v1/projects/{first_id}/artifacts/{first.id}",
        json={"title": "Renamed notes"},
    )

    assert rename.status_code == 200
    assert rename.json()["title"] == "Renamed notes"
    assert rename.json()["filename"] == "notes.md"
    assert "content" not in rename.json()
    assert (await service.read(first_id, first.id)).updated_at > first.updated_at
    assert (
        await client.patch(
            f"/api/v1/projects/{second_id}/artifacts/{first.id}",
            json={"title": "Wrong project"},
        )
    ).status_code == 404
    assert (
        await client.patch(
            f"/api/v1/projects/{first_id}/artifacts/{first.id}",
            json={"title": ""},
        )
    ).status_code == 422

    assert (
        await client.delete(f"/api/v1/projects/{second_id}/artifacts/{first.id}")
    ).status_code == 404
    assert (
        await client.delete(f"/api/v1/projects/{first_id}/artifacts/{first.id}")
    ).status_code == 204
    assert (
        await client.get(f"/api/v1/projects/{first_id}/artifacts/{first.id}")
    ).status_code == 404
    assert (await service.read(second_id, second.id)).content == "Other content"


@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".md",
        "notes.txt",
        "notes.MD",
        "../notes.md",
        "/notes.md",
        "nested/notes.md",
        "nested\\notes.md",
        "notes\x00.md",
        "notes\n.md",
        "a" * 253 + ".md",
        "/documents/paper.pdf",
        "/sources/page.md",
    ],
)
def test_flat_markdown_filename_validation_rejects_non_artifacts(filename) -> None:
    with pytest.raises(InvalidProjectArtifactError):
        validate_artifact_filename(filename)


async def test_storage_boundary_rejects_paths_and_database_enforces_flat_names(
    session_factory,
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Flat collection"))
    service = ProjectArtifactService(session_factory)
    for filename in ("../notes.md", "nested/notes.md", "paper.pdf"):
        with pytest.raises(InvalidProjectArtifactError):
            await service.write_file(project_id, filename, "Invalid")
        with pytest.raises(InvalidProjectArtifactError):
            await service.read_by_filename(project_id, filename)
        with pytest.raises(InvalidProjectArtifactError):
            await service.edit_file(project_id, filename, "Invalid", "Other")
    with pytest.raises(IntegrityError):
        async with session_factory.begin() as session:
            session.add(
                ProjectMarkdownArtifact(
                    project_id=project_id,
                    filename="nested/notes.md",
                    title="Bad",
                    content="Bad",
                )
            )
    with pytest.raises(InvalidProjectArtifactError):
        await service.write_file(project_id, "notes.md", "a\x00b")
    assert (await service.list(project_id)).items == []
    for filename in (".hidden.md", "Hölder notes.md", "NOTES.md", "notes.md"):
        assert (await service.write_file(project_id, filename, "")).filename == filename
    assert len((await service.list(project_id)).items) == 4


async def test_exact_edits_reject_missing_or_ambiguous_text_without_writing(
    session_factory,
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Exact edits"))
    service = ProjectArtifactService(session_factory)
    original = await service.write_file(project_id, "notes.md", "same same\n  exact  ")
    for old_string in ("", "missing", "same", "exact\n"):
        with pytest.raises(ProjectArtifactEditError):
            await service.edit_file(project_id, "notes.md", old_string, "replacement")
        assert await service.read(project_id, original.id) == original
    replaced = await service.edit_file(
        project_id, "notes.md", "same", "changed", replace_all=True
    )
    assert replaced.content == "changed changed\n  exact  "
    with pytest.raises(ProjectArtifactNotFoundError):
        await service.edit_file(project_id, "absent.md", "old", "new")


async def test_committed_artifacts_survive_chat_rollback_and_deletion(
    session_factory, client
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Durable notes"})
    ).json()
    other = (
        await client.post("/api/v1/projects", json={"name": "Surviving project"})
    ).json()
    project_id = UUID(project["id"])
    thread = await _create_chat_thread(client, project["id"], title="Originating chat")
    service = ProjectArtifactService(session_factory)
    survivor = await service.write_file(UUID(other["id"]), "notes.md", "Keep me")
    async with session_factory() as chat_session:
        chat = await chat_session.get(ChatThread, UUID(thread["id"]))
        chat.title = "Uncommitted chat turn"
        await chat_session.flush()
        artifact = await service.write_file(
            project_id, "notes.md", "Saved before failure"
        )
        await chat_session.rollback()
    assert (
        await client.delete(
            f"/api/v1/projects/{project_id}/chat/threads/{thread['id']}"
        )
    ).status_code == 204
    assert (
        await service.read(project_id, artifact.id)
    ).content == "Saved before failure"
    assert (await client.get(f"/api/v1/projects/{project_id}/artifacts")).json()[
        "items"
    ][0]["id"] == str(artifact.id)
    assert (await client.delete(f"/api/v1/projects/{project_id}")).status_code == 204
    async with session_factory() as session:
        assert await session.get(ProjectMarkdownArtifact, artifact.id) is None
    assert (await service.read(UUID(other["id"]), survivor.id)).content == "Keep me"


async def test_artifact_api_pages_reach_every_item_without_content(
    session_factory, client
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Paged notes"))
    service = ProjectArtifactService(session_factory)
    saved = [
        await service.write_file(project_id, f"note-{i}.md", "Large body")
        for i in range(5)
    ]
    found: list[str] = []
    cursor = None
    while True:
        params = {"limit": 2}
        if cursor is not None:
            params["cursor"] = cursor
        response = await client.get(
            f"/api/v1/projects/{project_id}/artifacts", params=params
        )
        assert response.status_code == 200
        page = response.json()
        assert len(page["items"]) <= 2
        assert all("content" not in item for item in page["items"])
        found.extend(item["id"] for item in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert len(found) == len(set(found)) == 5
    assert set(found) == {str(artifact.id) for artifact in saved}
    assert (
        await client.get(f"/api/v1/projects/{project_id}/artifacts?limit=201")
    ).status_code == 422


@pytest.mark.postgres_concurrency
async def test_concurrent_overwrites_and_exact_edits_share_one_artifact(
    session_factory,
) -> None:
    project_id = uuid4()
    async with session_factory.begin() as session:
        session.add(Project(id=project_id, name="Concurrent notes"))
    service = ProjectArtifactService(session_factory)
    written = await asyncio.gather(
        service.write_file(project_id, "notes.md", "one two"),
        service.write_file(project_id, "notes.md", "one two"),
    )
    assert written[0].id == written[1].id
    await asyncio.gather(
        service.edit_file(project_id, "notes.md", "one", "first"),
        service.edit_file(project_id, "notes.md", "two", "second"),
    )
    assert (await service.read(project_id, written[0].id)).content == "first second"
    async with session_factory() as session:
        assert len((await session.scalars(select(ProjectMarkdownArtifact))).all()) == 1
