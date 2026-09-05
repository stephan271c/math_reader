from __future__ import annotations

import json
from uuid import UUID

import pytest
from langchain.tools import ToolRuntime
from sqlalchemy import event, select

import app.statement_index.context as statement_context_module
import app.statement_index.name_search as statement_name_search_module
from app.chat.agent.tool.errors import ModelToolUnavailableError
from app.chat.agent.tool.project_documents import list_project_documents_impl
from app.chat.agent.tool.retrieval import retrieve_project_context_impl
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.tool.statement_search import statement_search_impl
from app.core.config import get_settings
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.documents.regions import AppLineRegion, AppPdfRegion
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from app.statement_index.models import DocumentStatement, DocumentStatementEdge
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows


def _embedding(leading_value: float) -> list[float]:
    return [leading_value] + [0.0] * (get_settings().pgvector_dimensions - 1)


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

    documents, artifact = await list_project_documents_impl(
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
        "source": "project",
        "reference": "scoped.pdf",
    }
    assert documents_by_id[second_document["id"]] == {
        "id": second_document["id"],
        "title": "second",
        "source": "project",
        "reference": "second.pdf",
    }
    assert {item["status"] for item in artifact["documents"]} == {
        "ocr_markdown_no_rag_chunks",
        "no_ocr_markdown",
    }


async def test_list_project_documents_returns_empty_compact_result(
    app_factory, session_factory
) -> None:
    project_id = await app_factory.create_project(name="Empty")

    result, artifact = await list_project_documents_impl(
        session_factory=session_factory,
        project_id=project_id,
    )

    assert result == {"documents": [], "truncated": False}
    assert artifact == {"documents": [], "truncated": False}


async def test_discovery_filename_and_statement_offset_read_the_canonical_passage(
    app_factory, session_factory
) -> None:
    filename = "数学 notes – proof & examples.pdf"
    project_id, document_id = await app_factory.create_project_with_document(
        title="Extracted paper title", original_filename=filename
    )
    statement_text = "Theorem 7. Every finite subgroup has finite order."
    markdown = f"# Introduction\n\n{statement_text}\nProof. Count its elements."
    await app_factory.mark_alignment_ready(document_id, markdown_text=markdown)
    statement_start = markdown.index(statement_text)
    async with session_factory() as session:
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "7",
                            "system_number": "1",
                            "statement": statement_text,
                            "markdown_start_offset": statement_start,
                            "markdown_end_offset": statement_start
                            + len(statement_text),
                        }
                    ]
                }
            ),
            ocr_markdown=markdown,
        )
        await session.commit()

    documents, _ = await list_project_documents_impl(
        session_factory=session_factory, project_id=project_id
    )
    discovered = documents["documents"][0]
    assert discovered["title"] == "Extracted paper title"
    assert discovered["reference"] == filename
    matches, _ = await statement_search_impl(
        session_factory=session_factory,
        project_id=project_id,
        query="Theorem 7",
        document_id=discovered["id"],
    )
    match = matches["matches"][0]
    assert (match["source"], match["reference"], match["offset"]) == (
        "project",
        filename,
        3,
    )
    read = next(
        tool
        for tool in build_pdf_chat_tools(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        )
        if tool.name == "read_source"
    )
    response = await read.ainvoke(
        {
            "name": "read_source",
            "args": {
                "source": match["source"],
                "reference": match["reference"],
                "offset": match["offset"],
                "limit": 1,
                "runtime": ToolRuntime(
                    state={},
                    context=_pdf_chat_model_call_context(project_id=str(project_id)),
                    config={},
                    stream_writer=lambda _: None,
                    tool_call_id="read-discovered-statement",
                    store=None,
                ),
            },
            "id": "read-discovered-statement",
            "type": "tool_call",
        }
    )
    result = json.loads(response.content)
    assert result["text"] == statement_text
    assert result["title"] == "Extracted paper title"
    assert result["next_offset"] == 4


@pytest.mark.parametrize(
    ("document_count", "expected_count", "expected_truncated"),
    [
        (0, 0, False),
        (1, 1, False),
        (500, 500, False),
        (501, 500, True),
    ],
)
async def test_list_project_documents_cap_boundaries(
    app_factory,
    session_factory,
    document_count: int,
    expected_count: int,
    expected_truncated: bool,
) -> None:
    if document_count:
        project_id, _ = await app_factory.create_project_with_document(
            title="document-0"
        )
    else:
        project_id = await app_factory.create_project(name="Empty boundary project")
    for index in range(1, document_count):
        await app_factory.add_project_document(
            project_id,
            title=f"document-{index}",
            status=DocumentStatus.uploaded,
            with_ocr=False,
        )

    source_query_parameters: list[object] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, context, executemany
        if "from documents join project_documents" in statement.lower():
            source_query_parameters.extend(
                parameters.values() if isinstance(parameters, dict) else parameters
            )

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        result, artifact = await list_project_documents_impl(
            session_factory=session_factory,
            project_id=project_id,
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert len(result["documents"]) == expected_count
    assert result["truncated"] is expected_truncated
    assert len(artifact["documents"]) == expected_count
    assert artifact["truncated"] is expected_truncated
    assert 501 in source_query_parameters


async def test_retrieve_project_context_defaults_to_project_and_can_filter_document(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    async def resolve_companion_geometry(_document_id, spans, *, session):
        del session
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=(AppPdfRegion(page_index=0, bbox_2d=(1, 2, 3, 4)),),
                line_regions=(AppLineRegion(page_index=0, bbox_2d=(1, 2, 3, 4)),),
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_context_module,
        "resolve_geometry_for_markdown_spans",
        resolve_companion_geometry,
    )
    project_id, first_document_id = await app_factory.create_project_with_document(
        title="first", status=DocumentStatus.indexed
    )
    second_document_id = await app_factory.add_project_document(
        project_id, title="second", status=DocumentStatus.indexed, with_ocr=False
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
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[],
                    embedding=_embedding(0.5),
                ),
                DocumentChunk(
                    document_id=UUID(second_document["id"]),
                    chunk_id="second-chunk",
                    text="Second document context.",
                    search_text="second document context",
                    markdown_start_offset=5,
                    markdown_end_offset=28,
                    statement_part_memberships_json=[
                        {"statement_index": 9, "parts": ["statement"]}
                    ],
                    embedding=_embedding(2.0),
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=8,
                    statement_type="Lemma",
                    author_label="8",
                    system_number="9",
                    statement_text="Lemma 8. Referenced metadata.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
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
                    proof_markdown_start_offset=81,
                    proof_markdown_end_offset=120,
                ),
                DocumentStatement(
                    document_id=UUID(second_document["id"]),
                    statement_index=10,
                    statement_type="Corollary",
                    author_label="10",
                    system_number="11",
                    statement_text="Corollary 10. Uses theorem 9.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
            ]
        )
        await session.flush()
        stored = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == UUID(second_document["id"])
                )
            )
        ).all()
        by_index = {item.statement_index: item for item in stored}
        session.add_all(
            [
                DocumentStatementEdge(
                    source_statement_id=by_index[9].id,
                    target_statement_id=by_index[8].id,
                    ordinal=0,
                ),
                DocumentStatementEdge(
                    source_statement_id=by_index[10].id,
                    target_statement_id=by_index[9].id,
                    ordinal=0,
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

    assert [item["source_ref"] for item in project_results] == [
        "D1:second-chunk",
        "D2:first-chunk",
    ]
    assert document_results[0]["source_ref"] == "second-chunk"
    assert [item["source"] for item in project_results] == ["project", "project"]
    assert [item["reference"] for item in project_results] == [
        "second.pdf",
        "scoped.pdf",
    ]
    assert "offset" not in project_results[0]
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
    assert project_results[0]["document_title"] == "second"
    assert project_artifact["sources"][0]["markdownLocation"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": 5,
        "end_offset": 28,
    }
    assert "page_indices" not in project_results[0]
    assert "pdf_regions" not in project_results[0]
    assert "line_regions" not in project_results[0]
    assert "statement_indices" not in project_results[0]
    assert "math_spans" not in project_results[0]
    assert set(project_results[0]) == {
        "document_id",
        "document_title",
        "source",
        "reference",
        "source_ref",
        "text",
        "statements",
        "additional_statement_parts",
    }
    assert project_artifact["sources"][0]["documentId"] == second_document["id"]
    assert project_artifact["sources"][0]["citationId"] == (
        f"{second_document['id']}:chunk:second-chunk"
    )
    assert project_artifact["sources"][0]["title"] == "second"
    assert project_artifact["sources"][0]["target"] is None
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


@pytest.mark.parametrize(
    ("with_ocr", "expected_message"),
    [
        (False, "no searchable text yet"),
        (True, "not indexed for retrieval yet"),
    ],
)
async def test_document_retrieval_explains_unavailable_text_or_index(
    app_factory,
    session_factory,
    with_ocr: bool,
    expected_message: str,
) -> None:
    if with_ocr:
        project_id, document_id = await app_factory.create_project_with_ocr_document()
    else:
        project_id, document_id = await app_factory.create_project_with_document()

    with pytest.raises(ModelToolUnavailableError, match=expected_message) as exc_info:
        await retrieve_project_context_impl(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            project_id=project_id,
            query="context",
            document_id=str(document_id),
        )
    if with_ocr:
        assert 'read_source with {"source": "project", "reference": "ocr.pdf"}' in str(
            exc_info.value
        )


async def test_source_pdf_without_ocr_recommends_read_source(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    await app_factory.add_artifact(document_id, source_pdf=b"%PDF-test-source")

    with pytest.raises(
        ModelToolUnavailableError, match="Use read_source with.*scoped.pdf"
    ):
        await retrieve_project_context_impl(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            project_id=project_id,
            query="context",
            document_id=str(document_id),
        )


async def test_unavailable_retrieval_does_not_truncate_a_long_filename_locator(
    app_factory, session_factory
) -> None:
    filename = "Long  name " + "数" * 230 + ".pdf"
    project_id, document_id = await app_factory.create_project_with_document(
        original_filename=filename
    )
    await app_factory.add_artifact(
        document_id, ocr_markdown="Ready for direct reading."
    )

    with pytest.raises(ModelToolUnavailableError) as caught:
        await retrieve_project_context_impl(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            project_id=project_id,
            query="context",
            document_id=str(document_id),
        )

    message = str(caught.value)
    assert len(message) <= 200
    assert 'source="project"' in message
    assert "exact reference from document context or list_project_documents" in message
    assert "Long" not in message


async def test_project_retrieval_explains_when_no_document_is_searchable(
    app_factory,
    session_factory,
) -> None:
    project_id, _ = await app_factory.create_project_with_ocr_document()

    with pytest.raises(ModelToolUnavailableError, match="No project documents"):
        await retrieve_project_context_impl(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            project_id=project_id,
            query="context",
        )


async def test_searchable_document_with_no_matches_returns_empty_success(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        status=DocumentStatus.indexed
    )
    async with session_factory() as session:
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="searchable",
                text="Searchable text.",
                search_text="searchable text",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[],
                embedding=_embedding(1.0),
            )
        )
        await session.commit()

    async def no_matches(*_args, **_kwargs):
        return []

    monkeypatch.setattr(RetrievalService, "retrieve", no_matches)
    result, artifact = await retrieve_project_context_impl(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        project_id=project_id,
        query="absent concept",
        document_id=str(document_id),
    )

    assert result == []
    assert artifact == {"sources": []}


async def test_retrieve_project_context_statement_relationships_use_names_only(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    async def resolve_companion_geometry(_document_id, spans, *, session):
        del session
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=(AppPdfRegion(page_index=0, bbox_2d=(1, 2, 3, 4)),),
                line_regions=(AppLineRegion(page_index=0, bbox_2d=(1, 2, 3, 4)),),
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_context_module,
        "resolve_geometry_for_markdown_spans",
        resolve_companion_geometry,
    )
    project_id, document_id = await app_factory.create_project_with_document(
        title="relationships.pdf", status=DocumentStatus.indexed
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
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[
                        {"statement_index": 3, "parts": ["statement"]}
                    ],
                    embedding=_embedding(1.0),
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="Lemma",
                    author_label="4.1",
                    system_number="2",
                    statement_text="Lemma 4.1.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=2,
                    statement_type="Proposition",
                    author_label="4.3",
                    system_number="3",
                    statement_text="Proposition 4.3.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=3,
                    statement_type="Lemma",
                    author_label="4.5",
                    system_number="4",
                    statement_text="Lemma 4.5.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=4,
                    statement_type="Theorem",
                    author_label="4.7",
                    system_number="5",
                    statement_text="Theorem 4.7.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                ),
            ]
        )
        await session.flush()
        stored = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        by_index = {item.statement_index: item for item in stored}
        session.add_all(
            [
                DocumentStatementEdge(
                    source_statement_id=by_index[3].id,
                    target_statement_id=by_index[1].id,
                    ordinal=0,
                ),
                DocumentStatementEdge(
                    source_statement_id=by_index[3].id,
                    target_statement_id=by_index[2].id,
                    ordinal=1,
                ),
                DocumentStatementEdge(
                    source_statement_id=by_index[4].id,
                    target_statement_id=by_index[3].id,
                    ordinal=0,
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
        title="delayed-proof.pdf", status=DocumentStatus.indexed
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

    async def resolve_companion_geometry(_document_id, spans, *, session):
        del session
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=(
                    AppPdfRegion(
                        page_index=1 if span.start == 10 else 5,
                        bbox_2d=(1, 2, 3, 4),
                    ),
                ),
                line_regions=(
                    AppLineRegion(
                        page_index=1 if span.start == 10 else 5,
                        bbox_2d=(1, 2, 3, 4),
                    ),
                ),
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_context_module,
        "resolve_geometry_for_markdown_spans",
        resolve_companion_geometry,
    )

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
                    statement_part_memberships_json=[
                        {"statement_index": 7, "parts": ["statement"]}
                    ],
                    embedding=_embedding(2.0),
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="proof-chunk",
                    text="Proof. Canonical selected delayed proof.",
                    search_text="proof canonical selected delayed proof",
                    markdown_start_offset=200,
                    markdown_end_offset=240,
                    statement_part_memberships_json=[
                        {"statement_index": 7, "parts": ["proof"]}
                    ],
                    embedding=_embedding(1.0),
                ),
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="not-selected",
                    text="An unselected lower-ranked chunk.",
                    search_text="unselected lower ranked chunk",
                    markdown_start_offset=300,
                    markdown_end_offset=330,
                    statement_part_memberships_json=[
                        {"statement_index": 8, "parts": ["statement"]}
                    ],
                    embedding=_embedding(0.1),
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
                    proof_markdown_start_offset=200,
                    proof_markdown_end_offset=240,
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=8,
                    statement_type="Lemma",
                    author_label="4.6",
                    system_number="9",
                    statement_text="Unselected statement.",
                    proof_text="Unselected proof must not be loaded.",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    proof_markdown_start_offset=1,
                    proof_markdown_end_offset=2,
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

    assert [source["chunkId"] for source in artifact["sources"]] == [
        "statement-chunk",
        "proof-chunk",
    ]
    assert [source["score"] for source in artifact["sources"]] == [1 / 61, 1 / 62]
    assert [item["text"] for item in results] == [
        "Theorem 4.5. Canonical selected statement.",
        "Proof. Canonical selected delayed proof.",
    ]
    assert [
        (companion["kind"], companion["text"])
        for companion in results[0]["additional_statement_parts"]
    ] == [("proof", "Proof. Canonical selected delayed proof.")]
    assert [
        (companion["kind"], companion["text"])
        for companion in results[1]["additional_statement_parts"]
    ] == [("statement", "Theorem 4.5. Canonical selected statement.")]
    assert full_record_requests == [[7]]
    assert [source["chunkId"] for source in artifact["sources"]] == [
        "statement-chunk",
        "proof-chunk",
    ]
    assert artifact["sources"][0]["target"] is None
    assert (
        artifact["sources"][0]["companions"][0]["target"]["regions"][0]["page_index"]
        == 5
    )
    assert artifact["sources"][1]["target"] is None
    assert (
        artifact["sources"][1]["companions"][0]["target"]["regions"][0]["page_index"]
        == 1
    )


async def test_statement_search_requires_document_and_returns_slim_payload_with_source(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    async def resolve_search_geometry(_document_id, spans, *, session):
        del session
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=(AppPdfRegion(page_index=2, bbox_2d=(1, 2, 3, 4)),),
                line_regions=(AppLineRegion(page_index=2, bbox_2d=(1, 2, 3, 4)),),
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_name_search_module,
        "resolve_geometry_for_markdown_spans",
        resolve_search_geometry,
    )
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
        await seed_statement_index_rows(
            session,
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
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 4,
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
                                "schema_version": "statement-location-v1",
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
                            "markdown_start_offset": 72,
                            "markdown_end_offset": 73,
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
        await seed_statement_index_rows(
            session,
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
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 43,
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5. Other project document result.",
        )
        await seed_statement_index_rows(
            session,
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
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 29,
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 4.5. External result.",
        )
        await session.commit()

    project_id = UUID(project["id"])
    current_document_id = current_document["id"]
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

    result, artifact = current_results
    assert result == {
        "matches": [
            {
                "name": "Theorem 4.5",
                "source": "project",
                "reference": "scoped.pdf",
                "statement": "Theorem 4.5. Main current result.",
                "proof": "Proof uses the preparatory bound.",
                "references": ["Lemma 4.4"],
                "used_by": ["Corollary 4.6"],
                "source_ref": f"{current_document['id']}:statement:1",
            }
        ]
    }
    source = artifact["sources"][0]
    assert source["documentId"] == current_document["id"]
    assert source["title"] == "current"
    assert source["statementIndex"] == 1
    assert source["name"] == "Theorem 4.5"
    assert source["rank"] == 1
    assert source["sourceRef"] == result["matches"][0]["source_ref"]
    assert source["markdownLocation"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": 5,
        "end_offset": 35,
    }
    assert source["proofMarkdownLocation"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": 36,
        "end_offset": 72,
    }
    assert source["target"] == {
        "kind": "lines",
        "regions": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
    }
    document_model, document_artifact = document_results
    assert document_model["matches"][0]["name"] == "Theorem 4.5"
    assert document_artifact["sources"][0]["title"] == "other"
    assert document_artifact["sources"][0]["statementIndex"] == 0
    assert missing_result == ({"matches": []}, {"sources": []})

    with pytest.raises(ValueError, match="not linked"):
        await statement_search_impl(
            session_factory=session_factory,
            project_id=project_id,
            query="Theorem 4.5",
            document_id=external_document["id"],
        )
