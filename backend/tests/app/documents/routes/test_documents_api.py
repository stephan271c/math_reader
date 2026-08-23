"""Document metadata, statement citation, and project-membership HTTP tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import event

import app.documents.routes.statements as statement_routes
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.regions import AppLineRegion, AppPdfRegion
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.rag.models import DocumentChunk
from app.statement_index.location_evidence import (
    GeometrySlice,
    StatementLocationEvidence,
    TextLocation,
)
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from doc_processing.text_spans import TextSpan


def _mock_alignment_geometry(
    monkeypatch,
    *,
    line_regions: tuple[AppLineRegion, ...] = (),
    pdf_regions: tuple[AppPdfRegion, ...] = (),
) -> None:
    async def resolve(document_id, spans, *, session):
        del document_id, session
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=pdf_regions,
                line_regions=line_regions,
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_routes,
        "resolve_geometry_for_markdown_spans",
        resolve,
    )


def _location_with_geometry(
    *,
    source_kind: Literal["statement", "proof"],
    span: TextSpan,
    geometry_span: TextSpan | None = None,
    role: Literal["canonical", "best_effort"] = "best_effort",
    navigation: bool = True,
    atomic_chunk_protection: bool = True,
    line_regions: tuple[AppLineRegion, ...] = (),
    pdf_regions: tuple[AppPdfRegion, ...] = (),
) -> StatementLocationEvidence:
    location = TextLocation(
        source_kind=source_kind,
        span=span,
        role=role,
        source_order=0,
        navigation=navigation,
        atomic_chunk_protection=atomic_chunk_protection,
    )
    geometry_slices = (
        (
            GeometrySlice(
                text_location_index=0,
                span=geometry_span or span,
                pdf_regions=pdf_regions,
                line_regions=line_regions,
            ),
        )
        if pdf_regions or line_regions
        else ()
    )
    return StatementLocationEvidence(
        text_locations=(location,),
        geometry_slices=geometry_slices,
    )


async def test_project_document_listing_selects_only_summary_scalars(
    session_factory,
    app_factory,
) -> None:
    project_id, _ = await app_factory.create_project_with_document(
        title="Projected document",
    )

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        statements.append(" ".join(statement.lower().split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            rows, next_cursor = await ProjectsRepository(
                session
            ).list_document_summaries(project_id, cursor=None, limit=50)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(rows) == 1
    assert next_cursor is None
    summary_select = next(
        statement
        for statement in statements
        if "from documents join project_documents" in statement
    )
    assert "document_artifacts" not in summary_select
    assert "source_pdf" not in summary_select
    assert "original_filename" not in summary_select
    assert "project_documents.created_at" in summary_select


async def test_get_document_statement_citation_target_prefers_line_geometry(
    client,
    session_factory,
    monkeypatch,
) -> None:
    _mock_alignment_geometry(
        monkeypatch,
        line_regions=(AppLineRegion(page_index=2, bbox_2d=(2, 3, 4, 5)),),
    )
    statement_text = "Theorem 4.5. A useful result."
    statement_location = _location_with_geometry(
        source_kind="statement",
        span=TextSpan(0, len(statement_text)),
        geometry_span=TextSpan(8, len(statement_text)),
        role="canonical",
        line_regions=(
            AppLineRegion(page_index=2, bbox_2d=None, global_line_index=11),
            AppLineRegion(page_index=2, bbox_2d=(2, 3, 4, 5)),
        ),
    )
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
            statement_text=statement_text,
            statement_text_origin="llm",
            body_repair_json=None,
            proof_text="Proof of Theorem 4.5.",
            markdown_start_offset=0,
            markdown_end_offset=len(statement_text),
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
                    "bbox_2d": None,
                    "global_line_index": 11,
                },
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [2, 3, 4, 5],
                    "source": "alignment",
                },
            ],
            statement_location_json=statement_location.to_payload(),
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

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/4/citation-target"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "document_id": str(document_id),
        "statement_index": 4,
        "name": "Theorem 4.5",
        "target": {
            "kind": "lines",
            "regions": [{"page_index": 2, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
        },
    }


async def test_get_document_statement_citation_target_bounds_line_geometry(
    client,
    session_factory,
    monkeypatch,
) -> None:
    _mock_alignment_geometry(
        monkeypatch,
        line_regions=tuple(
            AppLineRegion(page_index=index, bbox_2d=(index, 0, index + 1, 1))
            for index in range(64)
        ),
    )
    statement_text = "Theorem 1."
    statement_location = _location_with_geometry(
        source_kind="statement",
        span=TextSpan(0, len(statement_text)),
        role="canonical",
        line_regions=tuple(
            AppLineRegion(page_index=index, bbox_2d=(index, 0, index + 1, 1))
            for index in range(64)
        ),
    )
    async with session_factory() as session:
        document = Document(
            title="Bounded Statement",
            original_filename="bounded-statement.pdf",
            file_size=8,
            checksum_sha256="9" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=1,
                statement_type="Theorem",
                author_label="1",
                system_number="T1",
                statement_text=statement_text,
                markdown_start_offset=0,
                markdown_end_offset=len(statement_text),
                markdown_start_line=1,
                markdown_end_line=1,
                line_regions_json=[
                    {
                        "page_index": index,
                        "bbox_2d": [index, 0, index + 1, 1],
                    }
                    for index in range(65)
                ],
                statement_location_json=statement_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/1/citation-target"
    )

    assert response.status_code == 200
    regions = response.json()["target"]["regions"]
    assert len(regions) == 64
    assert [region["page_index"] for region in regions] == list(range(64))


async def test_get_document_statement_citation_target_falls_back_to_pdf_geometry(
    client,
    session_factory,
    monkeypatch,
) -> None:
    _mock_alignment_geometry(
        monkeypatch,
        line_regions=(AppLineRegion(page_index=1, bbox_2d=None, global_line_index=12),),
        pdf_regions=(AppPdfRegion(page_index=1, bbox_2d=(10, 20, 30, 40)),),
    )
    statement_text = "Lemma 2."
    statement_location = _location_with_geometry(
        source_kind="statement",
        span=TextSpan(0, len(statement_text)),
        role="canonical",
        line_regions=(AppLineRegion(page_index=1, bbox_2d=None, global_line_index=12),),
        pdf_regions=(AppPdfRegion(page_index=1, bbox_2d=(10, 20, 30, 40)),),
    )
    async with session_factory() as session:
        document = Document(
            title="PDF Statement",
            original_filename="pdf-statement.pdf",
            file_size=8,
            checksum_sha256="7" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=2,
                statement_type="Lemma",
                author_label="2",
                system_number="L2",
                statement_text=statement_text,
                markdown_start_offset=0,
                markdown_end_offset=len(statement_text),
                markdown_start_line=1,
                markdown_end_line=1,
                page_start_index=1,
                page_end_index=1,
                page_indices_json=[1],
                pdf_regions_json=[
                    {
                        "page_index": 1,
                        "bbox_2d": [10, 20, 30, 40],
                    }
                ],
                line_regions_json=[
                    {
                        "page_index": 1,
                        "bbox_2d": None,
                        "global_line_index": 12,
                    }
                ],
                statement_location_json=statement_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/2/citation-target"
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "statement_index": 2,
        "name": "Lemma 2",
        "target": {
            "kind": "pdf",
            "pageIndices": [1],
            "regions": [{"page_index": 1, "bbox_2d": [10.0, 20.0, 30.0, 40.0]}],
        },
    }


async def test_get_document_statement_citation_target_keeps_page_only_fallback_for_identity_only_lines(
    client,
    session_factory,
    monkeypatch,
) -> None:
    _mock_alignment_geometry(
        monkeypatch,
        line_regions=(
            AppLineRegion(
                page_index=4,
                bbox_2d=None,
                block_index=2,
                line_index=1,
            ),
        ),
    )
    statement_text = "Lemma 3."
    statement_location = _location_with_geometry(
        source_kind="statement",
        span=TextSpan(0, len(statement_text)),
        role="canonical",
        line_regions=(
            AppLineRegion(
                page_index=4,
                bbox_2d=None,
                block_index=2,
                line_index=1,
            ),
        ),
    )
    async with session_factory() as session:
        document = Document(
            title="Page-only Statement",
            original_filename="page-only-statement.pdf",
            file_size=8,
            checksum_sha256="6" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=3,
                statement_type="Lemma",
                author_label="3",
                system_number="L3",
                statement_text=statement_text,
                markdown_start_offset=0,
                markdown_end_offset=len(statement_text),
                markdown_start_line=1,
                markdown_end_line=1,
                page_start_index=4,
                page_end_index=4,
                page_indices_json=[4],
                line_regions_json=[
                    {
                        "page_index": 4,
                        "bbox_2d": None,
                        "block_index": 2,
                        "line_index": 1,
                    }
                ],
                statement_location_json=statement_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/3/citation-target"
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "statement_index": 3,
        "name": "Lemma 3",
        "target": {
            "kind": "pdf",
            "pageIndices": [4],
            "regions": [],
        },
    }


async def test_get_document_statement_citation_target_is_null_when_unlocated(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Unlocated Statement",
            original_filename="unlocated-statement.pdf",
            file_size=8,
            checksum_sha256="8" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=0,
                statement_type="Theorem",
                author_label=None,
                system_number="1",
                statement_text="An unlocated theorem.",
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/0/citation-target"
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "statement_index": 0,
        "name": "Theorem 1",
        "target": None,
    }


async def test_get_document_statement_citation_target_does_not_fallback_to_proof_snapshot(
    client,
    session_factory,
) -> None:
    proof_location = _location_with_geometry(
        source_kind="proof",
        span=TextSpan(20, 40),
        line_regions=(
            AppLineRegion(
                page_index=5,
                bbox_2d=(11.0, 21.0, 31.0, 41.0),
            ),
        ),
    )
    async with session_factory() as session:
        document = Document(
            title="Proof fallback",
            original_filename="proof-fallback.pdf",
            file_size=8,
            checksum_sha256="a" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=9,
                statement_type="Theorem",
                author_label="9",
                system_number="T9",
                statement_text="The provider theorem remains the displayed body.",
                proof_text="The located proof remains a navigation marker only.",
                proof_page_start_index=5,
                proof_page_end_index=5,
                proof_page_indices_json=[5],
                proof_pdf_regions_json=[{"page_index": 5, "bbox_2d": [10, 20, 30, 40]}],
                proof_line_regions_json=[
                    {"page_index": 5, "bbox_2d": [11, 21, 31, 41]}
                ],
                proof_location_json=proof_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/9/citation-target"
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "statement_index": 9,
        "name": "Theorem 9",
        "target": None,
    }


async def test_get_document_statement_citation_target_does_not_fallback_to_location_atoms(
    client,
    session_factory,
) -> None:
    statement_locations = (
        TextLocation(
            source_kind="statement",
            span=TextSpan(10, 20),
            role="best_effort",
            source_order=0,
            navigation=True,
            atomic_chunk_protection=True,
        ),
        TextLocation(
            source_kind="statement",
            span=TextSpan(60, 70),
            role="best_effort",
            source_order=1,
            navigation=True,
            atomic_chunk_protection=True,
        ),
    )
    statement_location = StatementLocationEvidence(
        text_locations=statement_locations,
        geometry_slices=(
            GeometrySlice(
                text_location_index=0,
                span=statement_locations[0].span,
                line_regions=(
                    AppLineRegion(page_index=2, bbox_2d=(10.0, 20.0, 30.0, 40.0)),
                ),
            ),
            GeometrySlice(
                text_location_index=1,
                span=statement_locations[1].span,
                line_regions=(
                    AppLineRegion(page_index=6, bbox_2d=(11.0, 21.0, 31.0, 41.0)),
                ),
            ),
        ),
    )
    proof_location = _location_with_geometry(
        source_kind="proof",
        span=TextSpan(90, 100),
        line_regions=(AppLineRegion(page_index=8, bbox_2d=(12.0, 22.0, 32.0, 42.0)),),
    )
    async with session_factory() as session:
        document = Document(
            title="Separated atom navigation",
            original_filename="separated-atoms.pdf",
            file_size=8,
            checksum_sha256="b" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=10,
                statement_type="Theorem",
                author_label="10",
                system_number="T10",
                statement_text="The displayed theorem remains provider text.",
                proof_text="A later proof marker.",
                page_start_index=4,
                page_end_index=4,
                page_indices_json=[4],
                line_regions_json=[
                    {"page_index": 4, "bbox_2d": [1, 2, 3, 4]},
                ],
                statement_location_json=statement_location.to_payload(),
                proof_location_json=proof_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/10/citation-target"
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "statement_index": 10,
        "name": "Theorem 10",
        "target": None,
    }


async def test_geometry_free_coarse_location_does_not_inherit_row_geometry(
    client,
    session_factory,
) -> None:
    statement_location = _location_with_geometry(
        source_kind="statement",
        span=TextSpan(10, 20),
    )
    async with session_factory() as session:
        document = Document(
            title="Geometry-free fragment",
            original_filename="geometry-free-fragment.pdf",
            file_size=8,
            checksum_sha256="c" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentStatement(
                document_id=document.id,
                statement_index=11,
                statement_type="Theorem",
                author_label="11",
                system_number="T11",
                statement_text="A provider statement with fragment evidence.",
                page_start_index=4,
                page_end_index=4,
                page_indices_json=[4],
                line_regions_json=[
                    {"page_index": 4, "bbox_2d": [1, 2, 3, 4]},
                ],
                statement_location_json=statement_location.to_payload(),
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/11/citation-target"
    )

    assert response.status_code == 200
    assert response.json()["target"] is None


async def test_get_document_statement_citation_target_returns_404_for_missing_statement(
    client,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        title="No Detail",
        original_filename="missing-detail.pdf",
        status=DocumentStatus.statements_ready,
    )

    response = await client.get(
        f"/api/v1/documents/{document_id}/statements/99/citation-target"
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_statement_not_found"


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
    assert payload["next_cursor"] is None
    assert payload["items"] == [
        {
            "id": str(document_id),
            "title": "Processing Document",
            "status": "statements_pending",
            "processing_progress": {
                "phase": "statement_extraction",
                "completed": 5,
                "total": 15,
                "unit": "parts",
            },
            "rag_indexing_state": None,
        }
    ]


async def test_project_document_listing_marks_live_statement_extraction_active(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Active extraction",
            original_filename="active.pdf",
            file_size=8,
            checksum_sha256="2" * 64,
            status=DocumentStatus.statements_pending,
            statement_extraction_task_id="active-task",
            statement_extraction_lease_expires_at=datetime.now(UTC)
            + timedelta(seconds=90),
        )
        session.add_all([project, document])
        await session.flush()
        session.add(ProjectDocument(project_id=project.id, document_id=document.id))
        await session.commit()
        project_id = project.id

    response = await client.get(f"/api/v1/projects/{project_id}/documents")

    assert response.status_code == 200
    assert response.json()["items"][0]["statement_extraction_active"] is True


async def test_project_document_listing_default_max_and_stable_keyset_pages(
    client,
    session_factory,
) -> None:
    common_created_at = datetime(2026, 1, 2, tzinfo=UTC)
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        session.add(project)
        await session.flush()
        documents = [
            Document(
                title=f"Document {index}",
                original_filename=f"document-{index}.pdf",
                file_size=1,
                checksum_sha256=f"{index:064x}",
                status=DocumentStatus.uploaded,
            )
            for index in range(102)
        ]
        session.add_all(documents)
        await session.flush()
        session.add_all(
            ProjectDocument(
                project_id=project.id,
                document_id=document.id,
                created_at=common_created_at,
                updated_at=common_created_at,
            )
            for document in documents
        )
        await session.commit()
        project_id = project.id
        expected_ids = [str(document.id) for document in documents]

    expected_ids.sort(reverse=True)
    default_page = await client.get(f"/api/v1/projects/{project_id}/documents")
    assert default_page.status_code == 200
    assert len(default_page.json()["items"]) == 50
    assert default_page.json()["next_cursor"] is not None

    max_page = await client.get(
        f"/api/v1/projects/{project_id}/documents",
        params={"limit": 100},
    )
    assert max_page.status_code == 200
    assert len(max_page.json()["items"]) == 100
    assert max_page.json()["next_cursor"] is not None
    too_large = await client.get(
        f"/api/v1/projects/{project_id}/documents",
        params={"limit": 101},
    )
    assert too_large.status_code == 422

    first_response = await client.get(
        f"/api/v1/projects/{project_id}/documents",
        params={"limit": 17},
    )
    assert first_response.status_code == 200
    first_page = first_response.json()
    collected = [item["id"] for item in first_page["items"]]
    cursor = first_page["next_cursor"]
    assert cursor is not None

    async with session_factory() as session:
        seen = await session.get(Document, UUID(collected[0]))
        unseen = await session.get(Document, UUID(expected_ids[-1]))
        assert seen is not None and unseen is not None
        seen.status = DocumentStatus.ocr_pending
        unseen.status = DocumentStatus.statements_pending
        unseen.processing_progress_json = {
            "phase": "statement_extraction",
            "completed": 1,
            "total": 2,
            "unit": "parts",
            "message": None,
        }
        await session.commit()

    while True:
        response = await client.get(
            f"/api/v1/projects/{project_id}/documents",
            params={"limit": 17, "cursor": cursor},
        )
        assert response.status_code == 200
        page = response.json()
        collected.extend(item["id"] for item in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break

    assert collected == expected_ids
    assert len(collected) == len(set(collected))

    invalid_cursor = await client.get(
        f"/api/v1/projects/{project_id}/documents",
        params={"cursor": str(uuid4())},
    )
    assert invalid_cursor.status_code == 200
    assert invalid_cursor.json() == {"items": [], "next_cursor": None}


async def test_project_document_statuses_are_owned_bounded_and_deduplicated(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        foreign_project = Project(name=f"Project {uuid4()}")
        first = Document(
            title="First",
            original_filename="first.pdf",
            file_size=1,
            checksum_sha256="a" * 64,
            status=DocumentStatus.statements_pending,
            processing_progress_json={
                "phase": "statement_extraction",
                "completed": 2,
                "total": 4,
                "unit": "parts",
                "message": "discarded",
            },
        )
        second = Document(
            title="Second",
            original_filename="second.pdf",
            file_size=1,
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        foreign = Document(
            title="Foreign",
            original_filename="foreign.pdf",
            file_size=1,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_pending,
        )
        session.add_all([project, foreign_project, first, second, foreign])
        await session.flush()
        session.add_all(
            [
                ProjectDocument(project_id=project.id, document_id=first.id),
                ProjectDocument(project_id=project.id, document_id=second.id),
                ProjectDocument(
                    project_id=foreign_project.id,
                    document_id=foreign.id,
                ),
            ]
        )
        await session.commit()
        project_id = project.id

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        statements.append(" ".join(statement.lower().split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        response = await client.post(
            f"/api/v1/projects/{project_id}/documents/status",
            json={
                "document_ids": [
                    str(second.id),
                    str(first.id),
                    str(second.id),
                    str(foreign.id),
                ]
            },
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": str(second.id),
            "status": "ocr_ready",
            "processing_progress": None,
            "rag_indexing_state": None,
        },
        {
            "id": str(first.id),
            "status": "statements_pending",
            "processing_progress": {
                "phase": "statement_extraction",
                "completed": 2,
                "total": 4,
                "unit": "parts",
            },
            "rag_indexing_state": None,
        },
    ]
    status_select = next(
        statement
        for statement in statements
        if "from documents join project_documents" in statement
    )
    assert "documents.title" not in status_select
    assert "document_artifacts" not in status_select

    too_many = await client.post(
        f"/api/v1/projects/{project_id}/documents/status",
        json={"document_ids": [str(uuid4()) for _ in range(101)]},
    )
    assert too_many.status_code == 422


async def test_project_document_status_request_requires_known_project(client) -> None:
    response = await client.post(
        f"/api/v1/projects/{uuid4()}/documents/status",
        json={"document_ids": [str(uuid4())]},
    )
    assert response.status_code == 404


async def test_project_document_summaries_hydrate_owned_ids_in_request_order(
    client,
    app_factory,
) -> None:
    project_id, first_id = await app_factory.create_project_with_document(
        title="First",
    )
    second_id = await app_factory.add_project_document(project_id, title="Second")
    _, foreign_id = await app_factory.create_project_with_document(title="Foreign")

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/summaries",
        json={
            "document_ids": [
                str(second_id),
                str(first_id),
                str(second_id),
                str(foreign_id),
            ]
        },
    )

    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [
        str(second_id),
        str(first_id),
    ]
    assert [item["title"] for item in response.json()] == ["Second", "First"]
    assert all(
        set(item)
        == {
            "id",
            "title",
            "status",
            "processing_progress",
            "rag_indexing_state",
        }
        for item in response.json()
    )


async def test_project_document_listing_compact_progress_has_no_message(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Compact Progress",
            original_filename="compact.pdf",
            file_size=8,
            checksum_sha256="d" * 64,
            status=DocumentStatus.statements_pending,
            processing_progress_json={
                "phase": "statement_extraction",
                "completed": 5,
                "total": 15,
                "unit": "parts",
                "message": "not exposed",
            },
        )
        session.add_all([project, document])
        await session.flush()
        session.add(ProjectDocument(project_id=project.id, document_id=document.id))
        await session.commit()
        project_id = project.id

    response = await client.get(f"/api/v1/projects/{project_id}/documents")
    assert response.status_code == 200
    progress = response.json()["items"][0]["processing_progress"]
    assert progress == {
        "phase": "statement_extraction",
        "completed": 5,
        "total": 15,
        "unit": "parts",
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
    payload_by_id = {item["id"]: item for item in response.json()["items"]}
    assert payload_by_id[str(empty_document_id)]["processing_progress"] is None
    assert payload_by_id[str(partial_document_id)]["processing_progress"] == {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
        "unit": "chunks",
    }
    assert not any("from document_chunks" in statement for statement in statements)
