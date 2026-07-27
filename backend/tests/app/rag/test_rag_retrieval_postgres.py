from __future__ import annotations

from uuid import UUID

import pytest

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RRF_K, RetrievalService


pytestmark = pytest.mark.postgres
_DIMENSIONS = 1024


def _vector(first: float) -> list[float]:
    return [first, *([0.0] * (_DIMENSIONS - 1))]


def _document(document_id: UUID, checksum_char: str) -> Document:
    return Document(
        id=document_id,
        title=f"Document {checksum_char}",
        original_filename=f"{checksum_char}.pdf",
        file_size=10,
        checksum_sha256=checksum_char * 64,
        status=DocumentStatus.indexed,
    )


def _chunk(
    chunk_pk: str,
    document_id: UUID,
    chunk_id: str,
    *,
    embedding: float,
    search_text: str,
) -> DocumentChunk:
    return DocumentChunk(
        id=UUID(chunk_pk),
        document_id=document_id,
        chunk_id=chunk_id,
        text=f"Canonical text for {chunk_id}.",
        search_text=search_text,
        embedding=_vector(embedding),
        pdf_regions_json=[],
        line_regions_json=[],
    )


async def test_production_retrieval_query_ranks_and_scopes_real_pgvector_rows(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("10000000-0000-0000-0000-000000000001")
    first_document_id = UUID("20000000-0000-0000-0000-000000000001")
    second_document_id = UUID("20000000-0000-0000-0000-000000000002")
    unlinked_document_id = UUID("20000000-0000-0000-0000-000000000003")
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda _query: _vector(1.0))

    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Postgres retrieval"))
        session.add_all(
            [
                _document(first_document_id, "a"),
                _document(second_document_id, "b"),
                _document(unlinked_document_id, "c"),
                ProjectDocument(
                    project_id=project_id,
                    document_id=first_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    document_id=second_document_id,
                ),
            ]
        )
        session.add_all(
            [
                _chunk(
                    "30000000-0000-0000-0000-000000000001",
                    first_document_id,
                    "fused",
                    embedding=0.9,
                    search_text="alpha target",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000002",
                    first_document_id,
                    "keyword-only",
                    embedding=-1.0,
                    search_text="alpha target",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000003",
                    first_document_id,
                    "semantic-only",
                    embedding=1.0,
                    search_text="geometry topology",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000004",
                    second_document_id,
                    "tied-a",
                    embedding=0.5,
                    search_text="unrelated",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000005",
                    second_document_id,
                    "tied-b",
                    embedding=0.5,
                    search_text="unrelated",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000006",
                    unlinked_document_id,
                    "unlinked",
                    embedding=10.0,
                    search_text="alpha target",
                ),
            ]
        )
        await session.commit()

    async with postgres_session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="alpha target",
            project_id=project_id,
            limit=5,
        )

    assert [result.chunk_id for result in results] == [
        "fused",
        "keyword-only",
        "semantic-only",
        "tied-a",
        "tied-b",
    ]
    assert [result.score for result in results] == pytest.approx(
        [
            1 / (RRF_K + 2) + 1 / (RRF_K + 1),
            1 / (RRF_K + 5) + 1 / (RRF_K + 2),
            1 / (RRF_K + 1),
            1 / (RRF_K + 3),
            1 / (RRF_K + 4),
        ]
    )
    assert all(result.chunk_id != "unlinked" for result in results)

    async with postgres_session_factory() as session:
        scoped = await RetrievalService(session).retrieve(
            query="alpha target",
            project_id=project_id,
            document_id=second_document_id,
            limit=5,
        )

    assert [result.chunk_id for result in scoped] == ["tied-a", "tied-b"]
