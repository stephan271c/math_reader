"""Document metadata, statement-catalog, and project-membership HTTP tests."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import event, inspect

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from tests.ocr_fixtures import canonical_ocr_payload
from tests.ocr_source_fixtures import one_page_pdf_with_text


async def test_get_document_returns_serialized_document(client, app_factory) -> None:
    document_id = await app_factory.create_document(
        title="Readable Document",
        original_filename="readable.pdf",
        status=DocumentStatus.uploaded,
    )

    response = await client.get(f"/api/v1/documents/{document_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == str(document_id)
    assert payload["title"] == "Readable Document"
    assert payload["original_filename"] == "readable.pdf"
    assert payload["file_size"] == 1
    assert payload["status"] == "uploaded"
    assert payload["project_ids"] == []


async def test_get_document_returns_404_when_missing(client) -> None:
    response = await client.get(f"/api/v1/documents/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


async def test_project_document_listing_does_not_load_large_artifact_fields(
    session_factory,
    app_factory,
) -> None:
    project_id = await app_factory.create_project()
    document_id = await app_factory.create_ocr_ready_document(
        title="Large Artifact",
        original_filename="large.pdf",
        source_pdf=one_page_pdf_with_text("Large artifact source."),
        ocr_markdown="line 1\nline 2",
        ocr_blocks_json=canonical_ocr_payload("line 1"),
    )
    await app_factory.link_document(project_id, document_id)

    async with session_factory() as session:
        documents = await ProjectsRepository(session).list_documents(project_id)

    assert len(documents) == 1
    artifact = documents[0].artifact
    assert artifact is not None
    unloaded = inspect(artifact).unloaded
    assert {
        "source_pdf",
        "annotated_pdf",
        "ocr_markdown",
        "ocr_blocks_json",
    }.issubset(unloaded)


async def test_list_document_statement_catalog_returns_lightweight_items(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Statement Document",
            original_filename="statements.pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        statement = DocumentStatement(
            document_id=document.id,
            statement_index=4,
            statement_type="Theorem",
            author_label="4.5",
            system_number="T4.5",
            statement_text="Theorem 4.5. A useful result.",
            markdown_start_line=12,
            markdown_end_line=14,
            page_start_index=2,
            page_end_index=2,
            page_indices_json=[2],
            pdf_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [1, 2, 3, 4],
                    "source": "statement_highlight",
                }
            ],
            line_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [2, 3, 4, 5],
                    "source": "alignment",
                }
            ],
        )
        session.add(statement)
        await session.flush()
        session.add(
            DocumentStatementLabel(
                document_statement_id=statement.id,
                document_id=document.id,
                label_kind="latex",
                normalized_type="theorem",
                normalized_label="thm:main",
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statement-catalog")

    assert response.status_code == 200
    payload = response.json()
    assert payload == [
        {
            "document_id": str(document_id),
            "document_title": "Statement Document",
            "statement_index": 4,
            "name": "Theorem 4.5",
            "statement_type": "Theorem",
            "author_label": "4.5",
            "system_number": "T4.5",
            "identifiers": [
                {
                    "kind": "declared_alias",
                    "normalized_type": "theorem",
                    "normalized_label": "thm:main",
                    "display_value": "thm:main",
                },
                {
                    "kind": "author_label",
                    "normalized_type": "theorem",
                    "normalized_label": "4.5",
                    "display_value": "4.5",
                },
                {
                    "kind": "system_number",
                    "normalized_type": "theorem",
                    "normalized_label": "t4.5",
                    "display_value": "T4.5",
                },
            ],
            "aliases": ["Theorem 4.5", "4.5", "T4.5", "thm:main"],
        }
    ]
    assert {
        "statement_text",
        "proof_text",
        "references",
        "used_by",
        "page_indices",
        "markdown_start_line",
        "markdown_end_line",
        "snippet",
        "line_regions",
        "pdf_regions",
    }.isdisjoint(payload[0])


async def test_list_document_statement_catalog_returns_empty_list_without_index(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="No Statements",
        original_filename="empty.pdf",
        status=DocumentStatus.ocr_ready,
    )

    response = await client.get(f"/api/v1/documents/{document_id}/statement-catalog")

    assert response.status_code == 200
    assert response.json() == []


async def test_list_document_statement_catalog_returns_404_for_missing_document(
    client,
) -> None:
    missing_document_id = uuid4()

    response = await client.get(
        f"/api/v1/documents/{missing_document_id}/statement-catalog"
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


async def test_get_document_statement_detail_returns_rich_context(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Statement Detail",
            original_filename="detail.pdf",
            file_size=8,
            checksum_sha256="4" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        theorem = DocumentStatement(
            document_id=document.id,
            statement_index=4,
            statement_type="Theorem",
            author_label="4.5",
            system_number="T4.5",
            statement_text="Theorem 4.5. A useful result.",
            statement_text_origin="llm",
            body_repair_json=None,
            proof_text="Proof of Theorem 4.5.",
            markdown_start_line=12,
            markdown_end_line=14,
            page_start_index=2,
            page_end_index=2,
            page_indices_json=[2],
            pdf_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [1, 2, 3, 4],
                    "source": "statement_highlight",
                }
            ],
            line_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [2, 3, 4, 5],
                    "source": "alignment",
                }
            ],
            proof_markdown_start_line=15,
            proof_markdown_end_line=18,
            proof_page_start_index=3,
            proof_page_end_index=3,
            proof_page_indices_json=[3],
            proof_pdf_regions_json=[
                {
                    "page_index": 3,
                    "page_number": 4,
                    "bbox_2d": [5, 6, 7, 8],
                    "source": "statement_highlight",
                }
            ],
            proof_line_regions_json=[
                {
                    "page_index": 3,
                    "page_number": 4,
                    "bbox_2d": [6, 7, 8, 9],
                    "source": "alignment",
                }
            ],
            references=[3],
            used_by=[5],
        )
        session.add_all(
            [
                DocumentStatement(
                    document_id=document.id,
                    statement_index=3,
                    statement_type="Lemma",
                    author_label="4.4",
                    system_number="4",
                    statement_text="Lemma 4.4. Supporting result.",
                ),
                theorem,
                DocumentStatement(
                    document_id=document.id,
                    statement_index=5,
                    statement_type="Corollary",
                    author_label="4.6",
                    system_number="6",
                    statement_text="Corollary 4.6. Uses theorem.",
                ),
            ]
        )
        await session.flush()
        session.add(
            DocumentStatementLabel(
                document_statement_id=theorem.id,
                document_id=document.id,
                label_kind="latex",
                normalized_type="theorem",
                normalized_label="thm:detail",
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statements/4")

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == str(document_id)
    assert payload["document_title"] == "Statement Detail"
    assert payload["statement_index"] == 4
    assert payload["name"] == "Theorem 4.5"
    assert payload["identifiers"] == [
        {
            "kind": "declared_alias",
            "normalized_type": "theorem",
            "normalized_label": "thm:detail",
            "display_value": "thm:detail",
        },
        {
            "kind": "author_label",
            "normalized_type": "theorem",
            "normalized_label": "4.5",
            "display_value": "4.5",
        },
        {
            "kind": "system_number",
            "normalized_type": "theorem",
            "normalized_label": "t4.5",
            "display_value": "T4.5",
        },
    ]
    assert payload["aliases"] == ["Theorem 4.5", "4.5", "T4.5", "thm:detail"]
    assert payload["statement_text"] == "Theorem 4.5. A useful result."
    assert payload["statement_text_origin"] == "llm"
    assert payload["body_repair"] is None
    assert payload["proof_text"] == "Proof of Theorem 4.5."
    assert payload["references"] == [3]
    assert payload["used_by"] == [5]
    assert payload["page_indices"] == [2]
    assert payload["pdf_regions"] == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert payload["line_regions"] == [
        {"page_index": 2, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}
    ]
    assert payload["markdown_start_line"] == 12
    assert payload["markdown_end_line"] == 14
    assert payload["proof_page_indices"] == [3]
    assert payload["proof_pdf_regions"] == [
        {"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}
    ]
    assert payload["proof_line_regions"] == [
        {"page_index": 3, "bbox_2d": [6.0, 7.0, 8.0, 9.0]}
    ]
    assert payload["proof_markdown_start_line"] == 15
    assert payload["proof_markdown_end_line"] == 18


async def test_get_document_statement_detail_returns_404_for_missing_statement(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="No Detail",
        original_filename="missing-detail.pdf",
        status=DocumentStatus.statements_ready,
    )

    response = await client.get(f"/api/v1/documents/{document_id}/statements/99")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_statement_not_found"


async def test_link_existing_document_into_new_project(
    client,
    app_factory,
) -> None:
    _source_project_id, document_id = await app_factory.create_project_with_document()
    target_project_id = await app_factory.create_project()

    link_response = await client.post(
        f"/api/v1/projects/{target_project_id}/documents/link-existing",
        json={"document_ids": [str(document_id)]},
    )
    assert link_response.status_code == 200
    assert link_response.json()[0]["id"] == str(document_id)

    second_project_docs = await client.get(
        f"/api/v1/projects/{target_project_id}/documents"
    )
    assert second_project_docs.status_code == 200
    assert [item["id"] for item in second_project_docs.json()] == [str(document_id)]


async def test_link_existing_documents_missing_id_does_not_commit_valid_link(
    client,
    session_factory,
    app_factory,
) -> None:
    source_project_id, document_id = await app_factory.create_project_with_document()
    target_project_id = await app_factory.create_project()
    missing_document_id = uuid4()

    response = await client.post(
        f"/api/v1/projects/{target_project_id}/documents/link-existing",
        json={"document_ids": [str(document_id), str(missing_document_id)]},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"
    async with session_factory() as session:
        assert await ProjectsRepository(session).has_document(
            source_project_id,
            document_id,
        )
        assert not await ProjectsRepository(session).has_document(
            target_project_id,
            document_id,
        )


async def test_project_document_listing_includes_processing_progress(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Processing Document",
            original_filename="processing.pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.statements_pending,
            processing_progress_json={
                "phase": "statement_extraction",
                "completed": 5,
                "total": 15,
                "unit": "parts",
                "message": None,
            },
        )
        session.add_all([project, document])
        await session.flush()
        session.add(ProjectDocument(project_id=project.id, document_id=document.id))
        await session.commit()
        project_id = project.id
        document_id = document.id

    response = await client.get(f"/api/v1/projects/{project_id}/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["id"] == str(document_id)
    assert payload[0]["processing_progress"] == {
        "phase": "statement_extraction",
        "completed": 5,
        "total": 15,
        "unit": "parts",
        "message": None,
    }


async def test_project_document_listing_uses_persisted_embedding_progress_without_recount(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        empty_document = Document(
            title="Not started",
            original_filename="not-started.pdf",
            file_size=8,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        partial_document = Document(
            title="Partially indexed",
            original_filename="partial.pdf",
            file_size=8,
            checksum_sha256="3" * 64,
            status=DocumentStatus.indexing_failed,
            processing_progress_json={
                "phase": "embedding",
                "completed": 1,
                "total": 2,
                "unit": "chunks",
                "message": None,
            },
        )
        session.add_all([project, empty_document, partial_document])
        await session.flush()
        session.add_all(
            [
                ProjectDocument(
                    project_id=project.id,
                    document_id=empty_document.id,
                ),
                ProjectDocument(
                    project_id=project.id,
                    document_id=partial_document.id,
                ),
                DocumentChunk(
                    document_id=partial_document.id,
                    chunk_id="chunk-1",
                    text="Embedded chunk",
                    search_text="embedded chunk",
                    embedding=[0.1],
                ),
                DocumentChunk(
                    document_id=partial_document.id,
                    chunk_id="chunk-2",
                    text="Pending chunk",
                    search_text="pending chunk",
                    embedding=[0.2],
                ),
            ]
        )
        await session.commit()
        project_id = project.id
        empty_document_id = empty_document.id
        partial_document_id = partial_document.id

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        statements.append(" ".join(statement.lower().split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        response = await client.get(f"/api/v1/projects/{project_id}/documents")
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert response.status_code == 200
    payload_by_id = {item["id"]: item for item in response.json()}
    assert payload_by_id[str(empty_document_id)]["processing_progress"] is None
    assert payload_by_id[str(partial_document_id)]["processing_progress"] == {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
        "unit": "chunks",
        "message": None,
    }
    assert not any("from document_chunks" in statement for statement in statements)


async def test_remove_project_document_unlinks_only_from_target_project(
    client,
    app_factory,
) -> None:
    first_project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf",
        original_filename="paper.pdf",
    )
    second_project_id = await app_factory.create_project(name="P2")

    link_response = await client.post(
        f"/api/v1/projects/{second_project_id}/documents/link-existing",
        json={"document_ids": [str(document_id)]},
    )
    assert link_response.status_code == 200

    remove_response = await client.delete(
        f"/api/v1/projects/{first_project_id}/documents/{document_id}"
    )
    assert remove_response.status_code == 204

    first_project_docs = await client.get(
        f"/api/v1/projects/{first_project_id}/documents"
    )
    assert first_project_docs.status_code == 200
    assert first_project_docs.json() == []

    second_project_docs = await client.get(
        f"/api/v1/projects/{second_project_id}/documents"
    )
    assert second_project_docs.status_code == 200
    assert [item["id"] for item in second_project_docs.json()] == [str(document_id)]
