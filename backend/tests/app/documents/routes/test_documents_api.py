"""Document API integration tests.

Scenario map:
- stale shard build-or-replace/fallback;
- source hash validation gates current page-shard reuse;
- missing shard fallback/raw resolution.
"""

from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import func, inspect, select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.documents.alignment.service import AlignmentIndexService
from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
)
from app.documents.serialization.documents import (
    _anchor_pages_from_persisted_json,
)
from app.documents.schemas import SelectionResolveRequest
from app.ingestion.ingest import DocumentIngestService
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from doc_processing.layout.alignment_policy import (
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
)
from doc_processing.layout.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
)
from tests.ocr_fixtures import canonical_ocr_payload
from tests.ocr_source_fixtures import one_page_pdf_with_text


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": 1, "y0": 0, "x1": 1, "y1": 10},
        {"x0": 0, "y0": 5, "x1": 10, "y1": 5},
        {"x0": True, "y0": 0, "x1": 10, "y1": 5},
    ],
)
async def test_selection_resolve_rejects_invalid_rectangles_at_request_boundary(
    client,
    rect: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={
            "pages": [{"page_index": 0, "rects": [rect]}],
            "text": "Selected text.",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "page",
    [
        {"page_index": "0", "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0.0, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": True, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0, "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}]},
    ],
)
async def test_selection_resolve_rejects_coerced_numeric_values_at_request_boundary(
    client,
    page: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={"pages": [page], "text": "Selected text."},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_selection_resolve_schema_rejects_non_finite_rectangles(value: float) -> None:
    with pytest.raises(ValidationError):
        SelectionResolveRequest(
            pages=[
                {
                    "page_index": 0,
                    "rects": [{"x0": value, "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            text="Selected text.",
        )


def test_selection_resolve_schema_rejects_reversed_rectangles() -> None:
    with pytest.raises(ValidationError, match="positive non-reversed area"):
        SelectionResolveRequest(
            pages=[
                {
                    "page_index": 0,
                    "rects": [{"x0": 10, "y0": 5, "x1": 0, "y1": 1}],
                }
            ],
            text="Selected text.",
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_chat_anchor_persisted_read_rejects_non_finite_rectangles(
    value: float,
) -> None:
    anchor = _chat_anchor_context()

    with pytest.raises(DocumentSelectionInvariantError):
        _anchor_pages_from_persisted_json(
            [
                {
                    "page_index": 0,
                    "rects": [{"x0": value, "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            anchor=anchor,
        )


def test_chat_anchor_persisted_read_rejects_overflowing_rectangles() -> None:
    anchor = _chat_anchor_context()

    with pytest.raises(DocumentSelectionInvariantError):
        _anchor_pages_from_persisted_json(
            [
                {
                    "page_index": 0,
                    "rects": [
                        {"x0": 10**400, "y0": 0, "x1": 10, "y1": 5},
                        {"x0": 2, "y0": 3, "x1": 4, "y1": 5},
                    ],
                }
            ],
            anchor=anchor,
        )


def _chat_anchor_context():
    return type(
        "AnchorContext",
        (),
        {"document_id": uuid4(), "id": uuid4()},
    )()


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
    assert "ocr_markdown_sha256" not in unloaded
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
            fidelity_json={
                "schema_version": 1,
                "outcome": "equivalent",
                "action": "keep_llm",
                "reason_codes": ["normalized_text_equal"],
                "tex_statement_id": "statement:4",
                "tex_source_tree_hash": "source-tree-v1",
            },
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
    assert payload["fidelity"] == {
        "schema_version": 1,
        "outcome": "equivalent",
        "action": "keep_llm",
        "reason_codes": ["normalized_text_equal"],
        "tex_statement_id": "statement:4",
        "tex_source_tree_hash": "source-tree-v1",
    }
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
    client, pdf_bytes: bytes
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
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


async def test_link_existing_document_is_idempotent_when_already_linked(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()

    responses = [
        await client.post(
            f"/api/v1/projects/{project['id']}/documents/link-existing",
            json={"document_ids": [document["id"]]},
        )
        for _ in range(2)
    ]

    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json()[0]["id"] for response in responses] == [
        document["id"],
        document["id"],
    ]
    async with session_factory() as session:
        link_count = await session.scalar(
            select(func.count())
            .select_from(ProjectDocument)
            .where(
                ProjectDocument.project_id == UUID(project["id"]),
                ProjectDocument.document_id == UUID(document["id"]),
            )
        )
    assert link_count == 1


async def test_link_existing_document_deduplicates_one_request(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()
    document = (
        await client.post(
            f"/api/v1/projects/{first_project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"title": "paper.pdf"},
        )
    ).json()

    response = await client.post(
        f"/api/v1/projects/{second_project['id']}/documents/link-existing",
        json={"document_ids": [document["id"], document["id"]]},
    )

    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [document["id"]]
    async with session_factory() as session:
        link_count = await session.scalar(
            select(func.count())
            .select_from(ProjectDocument)
            .where(
                ProjectDocument.project_id == UUID(second_project["id"]),
                ProjectDocument.document_id == UUID(document["id"]),
            )
        )
    assert link_count == 1


async def test_link_existing_documents_stages_only_missing_distinct_memberships(
    session_factory,
    app_factory,
) -> None:
    project_id, linked_document_id = await app_factory.create_project_with_document()
    new_document_id = await app_factory.create_document(
        title="New Link",
        original_filename="new-link.pdf",
        status=DocumentStatus.uploaded,
    )

    async with session_factory() as session:
        documents = await DocumentIngestService(session).link_existing_documents(
            project_id=project_id,
            document_ids=[
                linked_document_id,
                new_document_id,
                new_document_id,
                linked_document_id,
            ],
        )
        await session.commit()

    assert {document.id for document in documents} == {
        linked_document_id,
        new_document_id,
    }
    async with session_factory() as session:
        link_count = await session.scalar(
            select(func.count())
            .select_from(ProjectDocument)
            .where(ProjectDocument.project_id == project_id)
        )
    assert link_count == 2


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


async def test_link_existing_documents_service_does_not_commit_caller_session(
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Uncommitted Link",
            original_filename="uncommitted.pdf",
            file_size=8,
            checksum_sha256="9" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.commit()
        project_id = project.id
        document_id = document.id

    async with session_factory() as session:
        await DocumentIngestService(session).link_existing_documents(
            project_id=project_id,
            document_ids=[document_id],
        )
        await session.rollback()

    async with session_factory() as session:
        link = await session.get(
            ProjectDocument,
            {"project_id": project_id, "document_id": document_id},
        )

    assert link is None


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


async def test_remove_project_document_unlinks_only_from_target_project(
    client, pdf_bytes: bytes
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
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


async def test_document_chat_anchor_create_list_delete_validates_scope(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    thread = (
        await client.put(
            f"/api/v1/projects/{first_project['id']}/chat/threads/{uuid4()}",
            json={"title": "First project chat"},
        )
    ).json()
    other_thread = (
        await client.put(
            f"/api/v1/projects/{second_project['id']}/chat/threads/{uuid4()}",
            json={"title": "Second project chat"},
        )
    ).json()
    message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=message_id,
                thread_id=UUID(thread["id"]),
                role=ChatMessageRole.human,
                content="Explain this",
            )
        )
        await session.commit()

    body = {
        "thread_id": thread["id"],
        "message_id": str(message_id),
        "selected_text": "selected integral",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": {"start": 10, "end": 20},
        "sentence_indices": [0, 2],
    }
    create = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()
    assert "project_id" not in anchor
    assert anchor["document_id"] == document["id"]
    assert anchor["thread_id"] == thread["id"]
    assert anchor["message_id"] == str(message_id)
    assert anchor["selection_index"] is None
    assert anchor["selected_text"] == "selected integral"
    assert anchor["pages"] == body["pages"]
    assert anchor["source_offsets"] == {"start": 10, "end": 20}
    assert anchor["sentence_indices"] == [0, 2]

    listed = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [anchor["id"]]
    assert "project_id" not in listed.json()[0]

    link_response = await client.post(
        f"/api/v1/projects/{second_project['id']}/documents/link-existing",
        json={"document_ids": [document["id"]]},
    )
    assert link_response.status_code == 200

    listed_after_link = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert listed_after_link.status_code == 200
    assert [item["id"] for item in listed_after_link.json()] == [anchor["id"]]

    wrong_thread = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={**body, "thread_id": str(uuid4()), "message_id": None},
    )
    assert wrong_thread.status_code == 422
    assert wrong_thread.json()["error"]["code"] == "chat_thread_not_found_for_anchor"

    wrong_message_thread = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={**body, "thread_id": other_thread["id"]},
    )
    assert wrong_message_thread.status_code == 422
    assert (
        wrong_message_thread.json()["error"]["code"] == "chat_message_thread_mismatch"
    )

    delete = await client.delete(
        f"/api/v1/documents/{document['id']}/chat-anchors/{anchor['id']}"
    )
    assert delete.status_code == 204
    listed_after_delete = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert listed_after_delete.json() == []


async def test_document_chat_anchor_create_rejects_malformed_pages_before_persistence(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    thread = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "First project chat"},
        )
    ).json()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "selected_text": "selected integral",
            "pages": [{"page_index": 0, "rects": []}],
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    async with session_factory() as session:
        anchor_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChatAnchor)
            .where(DocumentChatAnchor.document_id == UUID(document["id"]))
        )
    assert anchor_count == 0


async def test_document_chat_anchor_create_accepts_null_sentence_indices(
    client,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    thread = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "First project chat"},
        )
    ).json()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "selected_text": "selected integral",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            "sentence_indices": None,
        },
    )

    assert response.status_code == 201
    assert response.json()["sentence_indices"] is None


async def test_document_chat_anchor_list_serializes_legacy_empty_pages_and_rects(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    thread = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "First project chat"},
        )
    ).json()

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="legacy empty pages",
                    pages_json=[],
                ),
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="legacy empty rects",
                    pages_json=[{"page_index": 0, "rects": []}],
                ),
            ]
        )
        await session.commit()

    listed = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    assert listed.status_code == 200
    anchors = {anchor["selected_text"]: anchor for anchor in listed.json()}
    assert anchors["legacy empty pages"]["pages"] == []
    assert anchors["legacy empty rects"]["pages"] == [{"page_index": 0, "rects": []}]


async def test_document_chat_anchor_delete_requires_matching_document(
    client,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()

    first_upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper-a.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper-a.pdf"},
    )
    first_document = first_upload.json()
    second_upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper-b.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper-b.pdf"},
    )
    second_document = second_upload.json()
    thread = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "Document chat"},
        )
    ).json()

    body = {
        "thread_id": thread["id"],
        "message_id": None,
        "selected_text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": None,
        "sentence_indices": None,
    }
    create = await client.post(
        f"/api/v1/documents/{first_document['id']}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()

    wrong_document_delete = await client.delete(
        f"/api/v1/documents/{second_document['id']}/chat-anchors/{anchor['id']}"
    )
    assert wrong_document_delete.status_code == 404

    listed_after_failed_delete = await client.get(
        f"/api/v1/documents/{first_document['id']}/chat-anchors"
    )
    assert listed_after_failed_delete.status_code == 200
    assert [item["id"] for item in listed_after_failed_delete.json()] == [anchor["id"]]


async def test_get_document_pdf_returns_source_bytes(client, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()

    response = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "inline; filename=" in response.headers["content-disposition"]
    assert response.content == pdf_bytes


async def test_annotated_pdf_save_serves_display_copy_and_preserves_originals(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
    annotated_pdf = one_page_pdf_with_text("Annotated display copy.")

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    document_id = UUID(document["id"])

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert stored is not None
        assert artifact is not None
        stored.status = DocumentStatus.ocr_ready
        artifact.ocr_markdown = "ocr"
        artifact.ocr_blocks_json = []
        artifact.rag_manifest_json = {"chunks": 1}
        await session.commit()

    save = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={"file": ("paper-annotated.pdf", annotated_pdf, "application/pdf")},
    )
    assert save.status_code == 200
    assert save.json() == {
        "document_id": document["id"],
        "annotation_revision": 1,
        "annotated_pdf_sha256": hashlib.sha256(annotated_pdf).hexdigest(),
        "has_annotated_pdf": True,
    }

    display = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert display.status_code == 200
    assert display.content == annotated_pdf

    original = await client.get(f"/api/v1/documents/{document['id']}/pdf/original")
    assert original.status_code == 200
    assert original.content == pdf_bytes

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert stored is not None
        assert artifact is not None
        assert stored.status == DocumentStatus.ocr_ready
        assert stored.checksum_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact.source_pdf == pdf_bytes
        assert artifact.annotated_pdf == annotated_pdf
        assert artifact.ocr_markdown == "ocr"
        assert artifact.ocr_blocks_json == []
        assert artifact.rag_manifest_json == {"chunks": 1}

    reset = await client.delete(f"/api/v1/documents/{document['id']}/pdf/annotated")
    assert reset.status_code == 200
    assert reset.json()["annotation_revision"] == 2
    assert reset.json()["has_annotated_pdf"] is False

    fallback = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert fallback.status_code == 200
    assert fallback.content == pdf_bytes


async def test_annotated_pdf_save_rejects_non_pdf(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    document_id = UUID(document["id"])

    response = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={"file": ("paper.pdf", b"not a pdf", "application/pdf")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pdf_upload"

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.annotated_pdf is None
        assert artifact.annotated_pdf_sha256 is None
        assert artifact.annotation_revision == 0

    accepted = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={
            "file": (
                "paper.txt",
                one_page_pdf_with_text("Content type is ignored."),
                "text/plain",
            )
        },
    )
    assert accepted.status_code == 200


@pytest.mark.parametrize("source_pdf", [b"", b"not a pdf"])
@pytest.mark.parametrize("method", ["put", "delete"])
async def test_annotated_pdf_mutations_reject_malformed_persisted_source_pdf(
    client,
    session_factory,
    pdf_bytes: bytes,
    source_pdf: bytes,
    method: str,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    document = upload.json()
    document_id = UUID(document["id"])

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.source_pdf = source_pdf
        await session.commit()

    with pytest.raises(DocumentSelectionInvariantError) as exc_info:
        if method == "put":
            await client.put(
                f"/api/v1/documents/{document['id']}/pdf/annotated",
                files={
                    "file": (
                        "paper-annotated.pdf",
                        one_page_pdf_with_text("Annotated display copy."),
                        "application/pdf",
                    )
                },
            )
        else:
            await client.delete(f"/api/v1/documents/{document['id']}/pdf/annotated")

    message = str(exc_info.value)
    assert f"document_id={document_id}" in message
    assert "source_pdf" in message


async def test_get_document_pdf_returns_404_when_artifact_is_missing(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="Broken Document",
        original_filename="broken.pdf",
    )

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"


async def test_selection_resolve_returns_alignment_unavailable_for_stale_cache(
    client,
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Document",
        original_filename="ready.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        stale_source_hashes = {
            "ocr_markdown_sha256": "0" * 64,
            "ocr_blocks_sha256": "2" * 64,
            "source_pdf_sha256": "3" * 64,
        }
        stale_alignment_json = {
            "version": ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": ALIGNMENT_VERSION,
            "document_id": str(document_id),
            "page_index": 0,
            "source_hashes": stale_source_hashes,
            "lines": [
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 2,
                    "line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                    "text": "Stale mapped raw.",
                    "markdown_fragments": [
                        {"markdown_offsets": {"start": 0, "end": 16}}
                    ],
                }
            ],
            "build_summary": {
                "line_count": 1,
                "mapped_line_count": 1,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=stale_source_hashes["ocr_markdown_sha256"],
                source_ocr_blocks_sha256=stale_source_hashes["ocr_blocks_sha256"],
                source_pdf_sha256=stale_source_hashes["source_pdf_sha256"],
                pdf_line_count=1,
                mapped_line_count=1,
                markdown_start_offset=0,
                markdown_end_offset=16,
                markdown_start_line=1,
                markdown_end_line=1,
                confidence="high",
                alignment_json=stale_alignment_json,
            )
        )
        await session.commit()

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )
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

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == []
    assert error["details"]["stale_page_indices"] == [0]

    async with session_factory() as session:
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert alignment_page is not None
        assert alignment_page.alignment_version == ALIGNMENT_VERSION
        assert alignment_page.source_ocr_markdown_sha256 == "0" * 64
        assert alignment_page.source_ocr_blocks_sha256 == "2" * 64
        assert alignment_page.source_pdf_sha256 == "3" * 64
        assert alignment_page.pdf_line_count == 1
        assert alignment_page.mapped_line_count == 1
        assert alignment_page.markdown_start_offset == 0
        assert alignment_page.markdown_end_offset == 16
        assert alignment_page.markdown_start_line == 1
        assert alignment_page.markdown_end_line == 1
        assert alignment_page.confidence == "high"
        assert alignment_page.alignment_json == stale_alignment_json


async def test_selection_resolve_returns_alignment_unavailable_for_missing_shard(
    client,
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Ready Without Alignment",
        original_filename="ready-without-alignment.pdf",
        markdown_text="Mapped markdown.",
    )

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )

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

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == [0]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_alignment_unavailable_for_partial_shards(
    client,
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_alignment_ready_document(
        title="Partially Aligned Document",
        original_filename="partially-aligned.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        current_alignment_json = {
            "version": ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": ALIGNMENT_VERSION,
            "alignment_policy_id": ALIGNMENT_POLICY_ID,
            "alignment_policy_provenance_version": ALIGNMENT_POLICY_PROVENANCE_VERSION,
            "alignment_policy_implementation_version": ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
            "normalization_profile_id": ALIGNMENT_NORMALIZATION_PROFILE_ID,
            "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
            "document_id": str(document_id),
            "page_index": 0,
            "source_hashes": {
                "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
                "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
                "source_pdf_sha256": artifact.source_pdf_sha256,
            },
            "page": {"page_index": 0, "width": 360.0, "height": 400.0},
            "lines": [],
            "build_summary": {
                "line_count": 0,
                "mapped_line_count": 0,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=artifact.ocr_markdown_sha256,
                source_ocr_blocks_sha256=artifact.ocr_blocks_sha256,
                source_pdf_sha256=artifact.source_pdf_sha256,
                pdf_line_count=0,
                mapped_line_count=0,
                alignment_json=current_alignment_json,
            )
        )
        await session.commit()

    async def fail_alignment_build_or_replace(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
                {
                    "page_index": 1,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0, 1]
    assert error["details"]["missing_page_indices"] == [1]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_ocr_not_ready_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Artifact",
            original_filename="missing-ocr-artifact.pdf",
            file_size=8,
            checksum_sha256="4" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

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

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"


@pytest.mark.parametrize("ocr_markdown", [None, "", " \n\t"])
async def test_selection_resolve_returns_ocr_not_ready_when_ocr_markdown_is_invalid(
    client,
    session_factory,
    ocr_markdown: str | None,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Invalid OCR Markdown",
            original_filename="invalid-ocr-markdown.pdf",
            file_size=8,
            checksum_sha256="5" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=[],
                ocr_markdown_sha256=None,
                ocr_blocks_sha256="6" * 64,
                source_pdf_sha256="7" * 64,
            )
        )
        document_id = document.id
        await session.commit()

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

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"
