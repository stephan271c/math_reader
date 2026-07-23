from __future__ import annotations

from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from app.chat.runs.document_loader import CachedProjectDocumentLoader
from app.chat.runs.selection_admission import admit_chat_selections
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot


def _document(document_id: UUID, title: str) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=str(document_id),
        title=title,
        status="uploaded",
        checksum_sha256=None,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )


class _UnexpectedLookupLoader:
    async def documents_by_id(self) -> dict[UUID, ProjectDocumentSnapshot]:
        raise AssertionError("empty selections should not request document lookup")


async def test_empty_selections_skip_document_lookup() -> None:
    assert (
        await admit_chat_selections(
            requests=(),
            document_loader=cast(Any, _UnexpectedLookupLoader()),
        )
        == ()
    )


async def test_cached_loader_reuses_membership_lookup_and_ordered_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = uuid4()
    first_id = uuid4()
    second_id = uuid4()
    documents = [_document(first_id, "First"), _document(second_id, "Second")]
    catalog_calls: list[UUID] = []

    async def list_document_snapshots(
        self: ProjectsRepository,
        queried_project_id: UUID,
    ) -> list[ProjectDocumentSnapshot]:
        catalog_calls.append(queried_project_id)
        return documents

    monkeypatch.setattr(
        ProjectsRepository,
        "list_document_snapshots",
        list_document_snapshots,
    )
    loader = CachedProjectDocumentLoader(
        session=cast(Any, None),
        project_id=project_id,
    )

    document_ids = await loader.document_ids()
    documents_by_id = await loader.documents_by_id()

    assert await loader.document_ids() is document_ids
    assert await loader.documents_by_id() is documents_by_id
    assert document_ids == frozenset((first_id, second_id))
    assert documents_by_id == {first_id: documents[0], second_id: documents[1]}
    assert await loader.list() == documents
    assert catalog_calls == [project_id]
