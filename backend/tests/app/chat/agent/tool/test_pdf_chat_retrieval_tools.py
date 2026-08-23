from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import event, select

from app.chat.agent.tool.document_target import resolve_statement_search_document_id
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.statement_search import statement_search_impl
from app.chat.context.current_pdf import CurrentPdfContext
from app.core.config import get_settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from app.statement_index.models import DocumentStatement
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements


from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


async def _retrieve_seeded_tool_chunks(
    service: RetrievalService,
    *,
    project_id: UUID,
    document_id: UUID | None = None,
    limit: int,
    **_kwargs,
):
    statement = (
        select(DocumentChunk)
        .join(
            ProjectDocument,
            ProjectDocument.document_id == DocumentChunk.document_id,
        )
        .where(ProjectDocument.project_id == project_id)
    )
    if document_id is not None:
        statement = statement.where(DocumentChunk.document_id == document_id)
    chunks = list((await service.session.scalars(statement)).all())
    chunks.sort(
        key=lambda chunk: (
            -float(chunk.embedding[0]),
            str(chunk.document_id),
            chunk.chunk_id,
        )
    )
    return [
        retrieval_result_from_persisted_chunk(chunk, score=1 / (60 + rank))
        for rank, chunk in enumerate(chunks[:limit], start=1)
    ]


async def test_list_project_documents_returns_project_documents(
    app_factory, session_factory
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document(
        title="first"
    )
    second_document_id = await app_factory.add_project_document(
        project_id, title="second", status=DocumentStatus.uploaded, with_ocr=False
    )
    project = {"id": str(project_id)}
    first_document = {"id": str(first_document_id)}
    second_document = {"id": str(second_document_id)}
    async with session_factory() as session:
        document = await session.get(Document, UUID(first_document["id"]))
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        await session.commit()

    documents = await list_project_documents_impl(
        session_factory=session_factory,
        project_id=UUID(project["id"]),
    )
    document_items = documents["documents"]
    documents_by_id = {document["id"]: document for document in document_items}

    assert documents["truncated"] is False
    assert {document["id"] for document in document_items} == {
        first_document["id"],
        second_document["id"],
    }
    assert documents_by_id[first_document["id"]] == {
        "id": first_document["id"],
        "title": "first",
        "status": "ocr_markdown_no_rag_chunks",
    }
    assert documents_by_id[second_document["id"]] == {
        "id": second_document["id"],
        "title": "second",
        "status": "no_ocr_markdown",
    }


async def test_list_project_documents_caps_sql_and_reports_truncation(
    app_factory, session_factory
) -> None:
    project_id, _ = await app_factory.create_project_with_document(title="document-0")
    for index in range(1, 52):
        await app_factory.add_project_document(
            project_id,
            title=f"document-{index}",
            status=DocumentStatus.uploaded,
            with_ocr=False,
        )

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        statements.append(" ".join(statement.lower().split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        result = await list_project_documents_impl(
            session_factory=session_factory,
            project_id=project_id,
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(result["documents"]) == 50
    assert result["truncated"] is True
    source_select = next(
        statement
        for statement in statements
        if "from documents join project_documents" in statement
    )
    assert " limit " in source_select


async def test_retrieve_project_context_defaults_to_project_and_can_filter_document(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document(
        title="first"
    )
    second_document_id = await app_factory.add_project_document(
        project_id, title="second", status=DocumentStatus.uploaded, with_ocr=False
    )
    _, other_document_id = await app_factory.create_project_with_document(title="other")
    project = {"id": str(project_id)}
    first_document = {"id": str(first_document_id)}
    second_document = {"id": str(second_document_id)}
    other_document = {"id": str(other_document_id)}
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_tool_chunks)

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(first_document["id"]),
                    chunk_id="first-chunk",
                    text="First document context.",
                    search_text="first document context",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    embedding=[0.5, 0.0],
                ),
                DocumentChunk(
                    document_id=UUID(second_document["id"]),
                    chunk_id="second-chunk",
                    text="Second document context.",
                    search_text="second document context",
                    markdown_start_offset=5,
                    markdown_end_offset=28,
                    markdown_start_line=2,
                    markdown_end_line=3,
                    page_indices_json=[0],
                    pdf_regions_json=[
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [1, 2, 3, 4],
                            "x0": 1,
                            "y0": 2,
                            "x1": 3,
                            "y1": 4,
                            "source": "ocr_block",
                        }
                    ],
                    line_regions_json=[
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [2, 3, 4, 5],
                            "x0": 2,
                            "y0": 3,
                            "x1": 4,
                            "y1": 5,
                            "source": "alignment",
                        }
                    ],
                    statement_indices_json=[9],
                    math_spans_json=["inline_math"],
                    embedding=[2.0, 0.0],
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=8,
                    statement_type="Lemma",
                    author_label="8",
                    system_number="9",
                    statement_text="Lemma 8. Referenced metadata.",
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=9,
                    statement_type="Theorem",
                    author_label="9",
                    system_number="10",
                    statement_text="Theorem 9. Retrieval metadata.",
                    proof_text="Proof of Theorem 9 retrieval metadata.",
                    markdown_start_offset=50,
                    markdown_end_offset=80,
                    markdown_start_line=11,
                    markdown_end_line=13,
                    page_start_index=4,
                    page_end_index=4,
                    page_indices_json=[4],
                    pdf_regions_json=[
                        {
                            "page_index": 4,
                            "page_number": 5,
                            "bbox_2d": [10, 20, 30, 40],
                            "source": "statement_highlight",
                        }
                    ],
                    line_regions_json=[
                        {
                            "page_index": 4,
                            "page_number": 5,
                            "bbox_2d": [11, 21, 31, 41],
                            "source": "alignment",
                        }
                    ],
                    proof_markdown_start_offset=81,
                    proof_markdown_end_offset=120,
                    proof_markdown_start_line=14,
                    proof_markdown_end_line=16,
                    proof_page_start_index=5,
                    proof_page_end_index=5,
                    proof_page_indices_json=[5],
                    proof_pdf_regions_json=[
                        {
                            "page_index": 5,
                            "page_number": 6,
                            "bbox_2d": [12, 22, 32, 42],
                            "source": "statement_highlight",
                        }
                    ],
                    proof_line_regions_json=[
                        {
                            "page_index": 5,
                            "page_number": 6,
                            "bbox_2d": [13, 23, 33, 43],
                            "source": "alignment",
                        }
                    ],
                    references=[8],
                    used_by=[10],
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=10,
                    statement_type="Corollary",
                    author_label="10",
                    system_number="11",
                    statement_text="Corollary 10. Uses theorem 9.",
                ),
            ]
        )
        await session.commit()

    project_id = UUID(project["id"])

    project_results, project_artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        project_id=project_id,
        query="context",
        limit=2,
    )
    document_results, document_artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        project_id=project_id,
        query="context",
        document_id=second_document["id"],
        limit=2,
    )

    assert [item["chunk_id"] for item in project_results] == [
        "second-chunk",
        "first-chunk",
    ]
    assert [item["chunk_id"] for item in document_results] == ["second-chunk"]
    assert [item["document_ref"] for item in project_results] == ["D1", "D2"]
    assert [item["source_ref"] for item in project_results] == [
        "D1:second-chunk",
        "D2:first-chunk",
    ]
    assert document_results[0]["document_ref"] == "D1"
    assert document_results[0]["source_ref"] == "second-chunk"
    assert set(project_artifact) == {"sources"}
    assert [source["chunkId"] for source in project_artifact["sources"]] == [
        "second-chunk",
        "first-chunk",
    ]
    assert [source["sourceRef"] for source in project_artifact["sources"]] == [
        "D1:second-chunk",
        "D2:first-chunk",
    ]
    assert [source["chunkId"] for source in document_artifact["sources"]] == [
        "second-chunk"
    ]
    assert document_artifact["sources"][0]["sourceRef"] == "second-chunk"
    assert (
        project_results[0]["citation_id"]
        == f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_results[0]["document_title"] == "second"
    assert project_results[0]["markdown_location"] == {
        "start_line": 2,
        "end_line": 3,
        "start_offset": 5,
        "end_offset": 28,
    }
    assert "page_indices" not in project_results[0]
    assert "pdf_regions" not in project_results[0]
    assert "line_regions" not in project_results[0]
    assert "statement_indices" not in project_results[0]
    assert "math_spans" not in project_results[0]
    assert project_artifact["sources"][0]["documentId"] == second_document["id"]
    assert project_artifact["sources"][0]["citationId"] == (
        f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_artifact["sources"][0]["title"] == "second"
    assert project_artifact["sources"][0]["target"] == {
        "kind": "lines",
        "regions": [{"page_index": 0, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
    }
    assert project_artifact["sources"][0]["snippet"] == "Second document context."
    assert project_results[0]["statements"] == [
        {
            "name": "Theorem 9",
            "references": ["Lemma 8"],
            "used_by": ["Corollary 10"],
        }
    ]
    assert "metadata" not in project_results[0]

    with pytest.raises(ValueError, match="not linked"):
        await retrieve_project_context_impl(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            project_id=project_id,
            query="context",
            document_id=other_document["id"],
            limit=2,
        )


async def test_retrieve_project_context_statement_relationships_use_names_only(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="relationships.pdf"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_tool_chunks)

    document_id = UUID(document["id"])
    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="relationship-chunk",
                    text="Lemma 4.5 depends on two earlier statements.",
                    search_text="lemma 4 5 depends on two earlier statements",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    statement_indices_json=[3],
                    embedding=[1.0, 0.0],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="Lemma",
                    author_label="4.1",
                    system_number="2",
                    statement_text="Lemma 4.1.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=2,
                    statement_type="Proposition",
                    author_label="4.3",
                    system_number="3",
                    statement_text="Proposition 4.3.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=3,
                    statement_type="Lemma",
                    author_label="4.5",
                    system_number="4",
                    statement_text="Lemma 4.5.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                    references=[1, 2],
                    used_by=[4],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=4,
                    statement_type="Theorem",
                    author_label="4.7",
                    system_number="5",
                    statement_text="Theorem 4.7.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                    references=[3],
                ),
            ]
        )
        await session.commit()

    results, artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        project_id=UUID(project["id"]),
        query="lemma",
        limit=1,
    )

    statement = results[0]["statements"][0]
    assert statement == {
        "name": "Lemma 4.5",
        "references": ["Lemma 4.1", "Proposition 4.3"],
        "used_by": ["Theorem 4.7"],
    }
    assert artifact["sources"][0]["chunkId"] == "relationship-chunk"


async def test_retrieve_project_context_enriches_both_selected_statement_parts_without_deduplication(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="delayed-proof.pdf"
    )
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_tool_chunks)
    full_record_requests: list[list[int]] = []
    original_get_statements = StatementIndexQueries.get_statements_by_indices

    async def record_full_statement_request(self, **kwargs):
        full_record_requests.append(list(kwargs["statement_indices"]))
        return await original_get_statements(self, **kwargs)

    monkeypatch.setattr(
        StatementIndexQueries,
        "get_statements_by_indices",
        record_full_statement_request,
    )

    statement_location = {
        "schema_version": "statement-location-v5",
        "text_locations": [
            {
                "source_kind": "statement",
                "span": {"start_offset": 10, "end_offset": 40},
                "role": "canonical",
                "source_order": 0,
                "navigation": True,
                "atomic_chunk_protection": True,
            }
        ],
        "geometry_slices": [
            {
                "text_location_index": 0,
                "span": {"start_offset": 10, "end_offset": 40},
                "pdf_regions": [],
                "line_regions": [{"page_index": 1, "bbox_2d": [1, 2, 3, 4]}],
            }
        ],
    }
    proof_location = {
        "schema_version": "statement-location-v5",
        "text_locations": [
            {
                "source_kind": "proof",
                "span": {"start_offset": 200, "end_offset": 240},
                "role": "canonical",
                "source_order": 0,
                "navigation": True,
                "atomic_chunk_protection": True,
            }
        ],
        "geometry_slices": [
            {
                "text_location_index": 0,
                "span": {"start_offset": 200, "end_offset": 240},
                "pdf_regions": [],
                "line_regions": [{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}],
            }
        ],
    }
    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="statement-chunk",
                    text="Theorem 4.5. Canonical selected statement.",
                    search_text="theorem 4 5 canonical selected statement",
                    markdown_start_offset=10,
                    markdown_end_offset=40,
                    markdown_start_line=2,
                    markdown_end_line=3,
                    page_indices_json=[1],
                    pdf_regions_json=[],
                    line_regions_json=[{"page_index": 1, "bbox_2d": [1, 2, 3, 4]}],
                    statement_indices_json=[7],
                    statement_part_memberships_json=[
                        {"statement_index": 7, "parts": ["statement"]}
                    ],
                    embedding=[2.0, 0.0],
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="proof-chunk",
                    text="Proof. Canonical selected delayed proof.",
                    search_text="proof canonical selected delayed proof",
                    markdown_start_offset=200,
                    markdown_end_offset=240,
                    markdown_start_line=20,
                    markdown_end_line=22,
                    page_indices_json=[5],
                    pdf_regions_json=[],
                    line_regions_json=[{"page_index": 5, "bbox_2d": [5, 6, 7, 8]}],
                    statement_indices_json=[7],
                    statement_part_memberships_json=[
                        {"statement_index": 7, "parts": ["proof"]}
                    ],
                    embedding=[1.0, 0.0],
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="not-selected",
                    text="An unselected lower-ranked chunk.",
                    search_text="unselected lower ranked chunk",
                    statement_indices_json=[8],
                    statement_part_memberships_json=[
                        {"statement_index": 8, "parts": ["statement"]}
                    ],
                    pdf_regions_json=[],
                    line_regions_json=[],
                    embedding=[0.1, 0.0],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=7,
                    statement_type="Theorem",
                    author_label="4.5",
                    system_number="8",
                    statement_text="Theorem 4.5. Canonical selected statement.",
                    proof_text="Proof. Canonical selected delayed proof.",
                    markdown_start_offset=10,
                    markdown_end_offset=40,
                    markdown_start_line=2,
                    markdown_end_line=3,
                    proof_markdown_start_offset=200,
                    proof_markdown_end_offset=240,
                    proof_markdown_start_line=20,
                    proof_markdown_end_line=22,
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                    statement_location_json=statement_location,
                    proof_location_json=proof_location,
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=8,
                    statement_type="Lemma",
                    author_label="4.6",
                    system_number="9",
                    statement_text="Unselected statement.",
                    proof_text="Unselected proof must not be loaded.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
            ]
        )
        await session.commit()

    results, artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        project_id=project_id,
        query="theorem proof",
        limit=2,
    )

    assert [item["chunk_id"] for item in results] == [
        "statement-chunk",
        "proof-chunk",
    ]
    assert [item["score"] for item in results] == [1 / 61, 1 / 62]
    assert [item["text"] for item in results] == [
        "Theorem 4.5. Canonical selected statement.",
        "Proof. Canonical selected delayed proof.",
    ]
    assert [
        (companion["part_kind"], companion["text"])
        for companion in results[0]["companions"]
    ] == [("proof", "Proof. Canonical selected delayed proof.")]
    assert [
        (companion["part_kind"], companion["text"])
        for companion in results[1]["companions"]
    ] == [("statement", "Theorem 4.5. Canonical selected statement.")]
    assert full_record_requests == [[7]]
    assert [source["chunkId"] for source in artifact["sources"]] == [
        "statement-chunk",
        "proof-chunk",
    ]
    assert artifact["sources"][0]["target"]["regions"][0]["page_index"] == 1
    assert (
        artifact["sources"][0]["companions"][0]["target"]["regions"][0]["page_index"]
        == 5
    )
    assert artifact["sources"][1]["target"]["regions"][0]["page_index"] == 5
    assert (
        artifact["sources"][1]["companions"][0]["target"]["regions"][0]["page_index"]
        == 1
    )


async def test_statement_search_defaults_to_current_pdf_and_returns_slim_payload_with_source(
    app_factory,
    session_factory,
) -> None:
    project_id, current_document_id = await app_factory.create_project_with_document(
        title="current"
    )
    other_document_id = await app_factory.add_project_document(
        project_id, title="other", status=DocumentStatus.uploaded, with_ocr=False
    )
    _, external_document_id = await app_factory.create_project_with_document(
        title="external"
    )
    project = {"id": str(project_id)}
    current_document = {"id": str(current_document_id)}
    other_document = {"id": str(other_document_id)}
    external_document = {"id": str(external_document_id)}

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=UUID(current_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.4",
                            "system_number": "1",
                            "statement": "Lemma 4.4. A preparatory bound.",
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "system_number": "2",
                            "statement": "Theorem 4.5. Main current result.",
                            "proof": "Proof uses the preparatory bound.",
                            "markdown_start_offset": 5,
                            "markdown_end_offset": 35,
                            "markdown_start_line": 2,
                            "markdown_end_line": 4,
                            "page_indices": [2],
                            "pdf_regions": [
                                {
                                    "page_index": 2,
                                    "bbox_2d": [1, 2, 3, 4],
                                }
                            ],
                            "line_regions": [{"page_index": 2, "global_line_index": 9}],
                            "statement_location": {
                                "schema_version": "statement-location-v5",
                                "text_locations": [
                                    {
                                        "source_kind": "statement",
                                        "span": {
                                            "start_offset": 5,
                                            "end_offset": 35,
                                        },
                                        "role": "canonical",
                                        "source_order": 0,
                                        "navigation": True,
                                        "atomic_chunk_protection": True,
                                    }
                                ],
                                "geometry_slices": [
                                    {
                                        "text_location_index": 0,
                                        "span": {
                                            "start_offset": 5,
                                            "end_offset": 35,
                                        },
                                        "pdf_regions": [
                                            {
                                                "page_index": 2,
                                                "bbox_2d": [1, 2, 3, 4],
                                            }
                                        ],
                                        "line_regions": [],
                                    }
                                ],
                            },
                            "proof_markdown_start_offset": 36,
                            "proof_markdown_end_offset": 72,
                            "proof_markdown_start_line": 5,
                            "proof_markdown_end_line": 7,
                            "proof_pdf_regions": [
                                {
                                    "page_index": 3,
                                    "bbox_2d": [5, 6, 7, 8],
                                }
                            ],
                            "proof_line_regions": [
                                {"page_index": 3, "global_line_index": 12}
                            ],
                            "equations": ["4.5"],
                            "references": [0],
                        },
                        {
                            "index": 2,
                            "type": "Corollary",
                            "author_label": "4.6",
                            "system_number": "3",
                            "statement": "Corollary 4.6. Uses Theorem 4.5.",
                            "references": [1],
                        },
                    ]
                }
            ),
            ocr_markdown=(
                "1234\n"
                "123456789\n"
                "123456789\n"
                "1234567890\n"
                "1234567890123\n"
                "12345678901234\n"
                "12345678"
            ),
        )
        await repository.replace_for_document(
            document_id=UUID(other_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "system_number": "1",
                            "statement": "Theorem 4.5. Other project document result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5. Other project document result.",
        )
        await repository.replace_for_document(
            document_id=UUID(external_document["id"]),
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.5",
                            "system_number": "1",
                            "statement": "Theorem 4.5. External result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5. External result.",
        )
        await session.commit()

    project_id = UUID(project["id"])
    context = _pdf_chat_context(
        project_id=project["id"],
        current_pdf=CurrentPdfContext(document_id=current_document["id"]),
    )
    current_document_id = resolve_statement_search_document_id(context, None)
    current_results = await statement_search_impl(
        session_factory=session_factory,
        project_id=project_id,
        query="Theorem 4.5",
        document_id=current_document_id,
    )
    document_results = await statement_search_impl(
        session_factory=session_factory,
        project_id=project_id,
        query="Theorem 4.5",
        document_id=other_document["id"],
    )
    missing_result = await statement_search_impl(
        session_factory=session_factory,
        project_id=project_id,
        query="Theorem 9.9",
        document_id=current_document_id,
    )

    assert current_results is not None
    result, artifact = current_results
    assert set(result) == {
        "document_id",
        "document_title",
        "name",
        "statement",
        "proof",
        "markdown_location",
        "proof_markdown_location",
        "equations",
        "references",
        "used_by",
        "name_resolution",
    }
    assert (result["document_title"], result["name"]) == ("current", "Theorem 4.5")
    assert result["name"] == "Theorem 4.5"
    assert result["statement"] == "Theorem 4.5. Main current result."
    assert result["proof"] == "Proof uses the preparatory bound."
    assert result["markdown_location"] == {
        "start_line": 2,
        "end_line": 4,
        "start_offset": 5,
        "end_offset": 35,
    }
    assert result["proof_markdown_location"] == {
        "start_line": 5,
        "end_line": 7,
        "start_offset": 36,
        "end_offset": 72,
    }
    assert result["equations"] == ["4.5"]
    assert result["references"] == ["Lemma 4.4"]
    assert result["used_by"] == ["Corollary 4.6"]
    assert "pdf_regions" not in result
    assert artifact == {
        "citationId": f"{current_document['id']}:statement:1",
        "documentId": current_document["id"],
        "title": "current",
        "statementIndex": 1,
        "name": "Theorem 4.5",
        "target": {
            "kind": "pdf",
            "pageIndices": [2],
            "regions": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
        },
    }
    assert document_results is not None
    document_model, document_artifact = document_results
    assert (document_model["document_title"], document_model["name"]) == (
        "other",
        "Theorem 4.5",
    )
    assert document_artifact["title"] == "other"
    assert document_artifact["statementIndex"] == 0
    assert missing_result is None

    with pytest.raises(ValueError, match="not linked"):
        await statement_search_impl(
            session_factory=session_factory,
            project_id=project_id,
            query="Theorem 4.5",
            document_id=external_document["id"],
        )
