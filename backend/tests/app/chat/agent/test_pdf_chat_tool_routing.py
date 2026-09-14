"""Exercise the documented routes through the real PDF chat agent.

Calls are scripted: these tests check the instructions actually received by the
model and the resulting tool/evidence contracts, not a language model's judgment.
Only semantic ranking is replaced; document reads and artifact writes are real.
"""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import pymupdf
import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr
from sqlalchemy import select

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPage
from app.chat.virtual_paths import document_virtual_path
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.projects.artifacts import ProjectArtifactService
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService, resolve_current_retrieval_geometry
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    _prepared_pdf_chat_context,
    _seed_ready_document,
    create_test_pdf_chat_agent,
)
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows


MARKDOWN = (
    "# Chapter 1 Introduction\n"
    "The introduction supplies background.\n"
    "# Chapter 3 Sheaves\n"
    "Sheaves glue compatible local sections uniquely.\n"
    "## 3.1 The gluing condition\n"
    "Theorem 3.1. Compatible local sections glue uniquely.\n"
    "The proof checks existence and uniqueness."
)


class _RecordingScriptedModel(ScriptedToolChatModel):
    _descriptions: dict[str, str] = PrivateAttr(default_factory=dict)
    _requests: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        del tool_choice, kwargs
        for bound_tool in tools:
            assert isinstance(bound_tool, BaseTool)
            self._descriptions[bound_tool.name] = bound_tool.description
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._requests.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


async def _run_script(
    session_factory,
    project_id: UUID,
    prompt: str,
    calls: list[tuple[str, dict]],
    *,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
):
    model = _RecordingScriptedModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": f"route-{index}"}],
            )
            for index, (name, args) in enumerate(calls)
        ]
        + [AIMessage(content="The answer is ready.")]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    system_prompt = build_pdf_chat_system_prompt(
        _prepared_pdf_chat_context(project_id=project_id, current_pdf=current_pdf)
    )
    result = await agent.ainvoke(
        {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ]
        },
        config={"configurable": {"thread_id": str(uuid4())}},
        context=_pdf_chat_model_call_context(
            project_id=str(project_id), current_pdf=current_pdf
        ),
    )
    tools = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert [(message.name, message.status) for message in tools] == [
        (name, "success") for name, _args in calls
    ]
    assert any(
        isinstance(message, SystemMessage) and system_prompt in str(message.content)
        for message in model._requests[0]
    )
    return tools, model


@pytest.fixture
async def routing_document(app_factory, session_factory):
    project_id, document_id = await app_factory.create_project_with_document(
        title="Sheaves"
    )
    await _seed_ready_document(session_factory, str(document_id), markdown=MARKDOWN)
    async with session_factory.begin() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None and artifact is not None and artifact.source_pdf
        line_index = build_pdf_line_index(artifact.source_pdf)
        lines = MARKDOWN.splitlines(keepends=True)
        assert len(lines) == len(line_index.lines)
        mappings = []
        start = 0
        for line, pdf_line in zip(lines, line_index.lines, strict=True):
            mappings.append(
                {
                    "markdown_start": start,
                    "markdown_end": start + len(line.rstrip("\n")),
                    "global_pdf_line_index": pdf_line.global_line_index,
                }
            )
            start += len(line)
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                pipeline_generation_id=document.pipeline_generation_id,
                ocr_revision=artifact.ocr_revision,
                alignment_version=ALIGNMENT_VERSION,
                alignment_json={"mappings": mappings},
            )
        )
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert chunk is not None
        chunk.text = MARKDOWN.splitlines()[3]
        chunk.search_text = chunk.text.lower()
        chunk.markdown_start_offset = MARKDOWN.index(chunk.text)
        chunk.markdown_end_offset = chunk.markdown_start_offset + len(chunk.text)
    return project_id, document_id


@pytest.mark.parametrize(
    "more_context", [False, True], ids=["chunks-suffice", "read-surroundings"]
)
async def test_semantic_pdf_route_returns_evidence_and_optional_read_continuation(
    routing_document, session_factory, monkeypatch, more_context
):
    project_id, document_id = routing_document
    retrieval_queries = []

    async def retrieve_seeded_chunk(service, *, query, project_id, document_id, limit):
        assert project_id == routing_document[0]
        assert document_id == routing_document[1]
        assert limit > 0
        retrieval_queries.append(query)
        chunk = await service.session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert chunk is not None
        results = [retrieval_result_from_persisted_chunk(chunk, score=1)]
        await resolve_current_retrieval_geometry(results, session=service.session)
        return results

    monkeypatch.setattr(RetrievalService, "retrieve", retrieve_seeded_chunk)
    path = document_virtual_path(document_id)
    calls = [
        (
            "search_project",
            {"query": "sheaves", "scope": "document", "document_id": str(document_id)},
        )
    ]
    if more_context:
        calls.append(("read_file", {"file_path": path, "start_line": 4, "limit": 3}))
    messages, model = await _run_script(
        session_factory,
        project_id,
        "Where in this paper do they discuss sheaves?",
        calls,
        current_pdf=CurrentPdfContext(document_id=str(document_id), name="Sheaves"),
    )

    assert retrieval_queries == ["sheaves"]
    hit = json.loads(messages[0].content)[0]
    assert hit["text"] == "Sheaves glue compatible local sections uniquely."
    assert hit["file_path"] == path and hit["start_line"] == 4
    assert hit["source_ref"]
    assert "semantic RAG search first" in model._descriptions["search_project"]
    assert "more contiguous context" in model._descriptions["search_project"]
    if more_context:
        assert messages[1].artifact["exact_source_text"] == "\n".join(
            MARKDOWN.splitlines()[3:6]
        )
        assert "Theorem 3.1" in messages[1].content
    assert not (await ProjectArtifactService(session_factory).list(project_id)).items


async def test_named_theorem_route_uses_real_statement_index(
    routing_document, session_factory
):
    project_id, document_id = routing_document
    statement = MARKDOWN.splitlines()[5]
    start = MARKDOWN.index(statement)
    async with session_factory.begin() as session:
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            ocr_markdown=MARKDOWN,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "3.1",
                            "system_number": "1",
                            "statement": statement,
                            "markdown_start_offset": start,
                            "markdown_end_offset": start + len(statement),
                        }
                    ]
                }
            ),
        )
    messages, model = await _run_script(
        session_factory,
        project_id,
        "Find Theorem 3.1 in this paper.",
        [
            (
                "search_statements",
                {"query": "Theorem 3.1", "document_id": str(document_id)},
            )
        ],
        current_pdf=CurrentPdfContext(document_id=str(document_id), name="Sheaves"),
    )
    match = json.loads(messages[0].content)["matches"][0]
    assert match["name"] == "Theorem 3.1"
    assert match["statement"] == statement
    assert match["file_path"] == document_virtual_path(document_id)
    assert match["start_line"] == 6
    assert "named theorem" in model._descriptions["search_statements"]


async def test_known_line_route_reads_directly_without_inventory(
    routing_document, session_factory
):
    project_id, document_id = routing_document
    path = document_virtual_path(document_id)
    messages, model = await _run_script(
        session_factory,
        project_id,
        f"Continue reading {path} from line 6 for two lines.",
        [("read_file", {"file_path": path, "start_line": 6, "limit": 2})],
    )
    assert messages[0].artifact["exact_source_text"] == "\n".join(
        MARKDOWN.splitlines()[5:7]
    )
    assert "known Math Reader source" in model._descriptions["read_file"]
    assert (
        "Skip listing when context already supplies an exact path"
        in model._descriptions["ls"]
    )


@pytest.mark.parametrize(
    ("kind", "heading", "start_line"),
    [("chapter", "3", 3), ("section", "3.1", 5)],
)
async def test_structural_location_route_reads_resolved_heading(
    routing_document, session_factory, kind, heading, start_line
):
    project_id, document_id = routing_document
    messages, model = await _run_script(
        session_factory,
        project_id,
        f"Read {kind} {heading} in this paper.",
        [
            (
                "read_file",
                {
                    "file_path": document_virtual_path(document_id),
                    "location": {"kind": kind, "heading": heading},
                    "limit": 2,
                },
            )
        ],
        current_pdf=CurrentPdfContext(document_id=str(document_id), name="Sheaves"),
    )
    assert messages[0].artifact["exact_source_text"] == "\n".join(
        MARKDOWN.splitlines()[start_line - 1 : start_line + 1]
    )
    assert (
        f"File: {document_virtual_path(document_id)}; start_line={start_line}; "
        f"end_line={start_line + 1}; next_line={start_line + 2}\n\n"
    ) in messages[0].content
    assert f"start_line={start_line + 2})." in messages[0].content
    assert (
        "Never guess a source line from a page or chapter"
        in model._descriptions["read_file"]
    )


@pytest.mark.parametrize("current", [False, True], ids=["page-40", "current-page"])
async def test_pdf_page_route_resolves_page_without_model_line_arithmetic(
    app_factory, session_factory, current
):
    project_id, document_id = await app_factory.create_project_with_document(
        title="Forty pages"
    )
    with pymupdf.open() as pdf:
        for page_number in range(1, 41):
            page = pdf.new_page(width=360, height=400)
            page.insert_text((48, 72), f"PDF page {page_number}", fontsize=12)
            page.insert_text(
                (48, 92), f"Context on PDF page {page_number}", fontsize=12
            )
        source_pdf = pdf.tobytes()
    await app_factory.add_artifact(document_id, source_pdf=source_pdf)
    path = document_virtual_path(document_id)
    arguments = (
        {"location": {"kind": "current"}, "limit": 2}
        if current
        else {"file_path": path, "location": {"kind": "page", "page": 40}, "limit": 2}
    )
    messages, model = await _run_script(
        session_factory,
        project_id,
        "Continue at my current reading position."
        if current
        else f"Read PDF page 40 of {path}.",
        [("read_file", arguments)],
        current_pdf=CurrentPdfContext(
            document_id=str(document_id),
            name="Forty pages",
            page=CurrentPdfPage(page_index=39, markdown_window=None),
        ),
    )
    assert (
        messages[0].artifact["exact_source_text"]
        == "PDF page 40\nContext on PDF page 40"
    )
    assert messages[0].artifact["startLine"] == 79
    assert messages[0].artifact["endLine"] == 80
    assert (
        f"File: {path}; start_line=79; end_line=80; next_line=None\n\n"
        "PDF page 40\nContext on PDF page 40"
    ) in messages[0].content
    assert "Continue with read_file" not in messages[0].content
    assert "PDF page" in model._descriptions["read_file"]


async def test_note_read_preserves_markdown_and_long_math_lines_with_continuation(
    app_factory, session_factory
):
    project_id, _document_id = await app_factory.create_project_with_document()
    math_line = "$$" + " + ".join(f"x_{{{index}}}" for index in range(700)) + "$$"
    assert len(math_line) > 5_000
    window = f"## Calculation\n\n{math_line}\n\n```tex\n  x = y\n```"
    await ProjectArtifactService(session_factory).write_file(
        project_id, "calculation.md", f"# Notes\n{window}\nConclusion"
    )
    path = "/notes/calculation.md"
    messages, _model = await _run_script(
        session_factory,
        project_id,
        "Read the calculation and then its conclusion.",
        [
            ("read_file", {"file_path": path, "start_line": 2, "limit": 7}),
            ("read_file", {"file_path": path, "start_line": 9}),
        ],
    )

    assert messages[0].content == (
        f"File: {path}; start_line=2; end_line=8; next_line=9\n\n{window}\n\n"
        f"Continue with read_file(file_path={path!r}, start_line=9)."
    )
    assert messages[1].content == (
        f"File: {path}; start_line=9; end_line=9; next_line=None\n\nConclusion"
    )


@pytest.mark.parametrize("path", ["/documents/", "/notes/"])
async def test_inventory_route_lists_available_documents_or_artifacts(
    routing_document, session_factory, path
):
    project_id, document_id = routing_document
    expected_path = document_virtual_path(document_id)
    if path == "/notes/":
        await ProjectArtifactService(session_factory).write_file(
            project_id, "summary.md", "Saved summary"
        )
        expected_path = "/notes/summary.md"
    messages, model = await _run_script(
        session_factory,
        project_id,
        "List available project PDFs."
        if path == "/documents/"
        else "List my saved artifacts.",
        [("ls", {"path": path})],
    )
    assert expected_path in messages[0].content
    assert "when an inventory is needed" in model._descriptions["ls"]


async def test_ordinary_answer_stays_in_chat(routing_document, session_factory):
    project_id, _document_id = routing_document
    messages, model = await _run_script(
        session_factory, project_id, "What is two plus two?", []
    )
    assert messages == []
    assert not (await ProjectArtifactService(session_factory).list(project_id)).items
    for name in ("write_file", "edit_file"):
        assert "explicitly asks" in model._descriptions[name]
        assert "answers stay in chat" in model._descriptions[name]


@pytest.mark.parametrize("edit", [False, True], ids=["explicit-save", "explicit-edit"])
async def test_explicit_artifact_request_persists_requested_change(
    routing_document, session_factory, edit
):
    project_id, _document_id = routing_document
    service = ProjectArtifactService(session_factory)
    original = None
    if edit:
        original = await service.write_file(
            project_id, "summary.md", "Draft explanation"
        )
    name, arguments, prompt = (
        (
            "edit_file",
            {
                "file_path": "/notes/summary.md",
                "old_string": "Draft",
                "new_string": "Revised",
            },
            "Edit summary.md: replace Draft with Revised.",
        )
        if edit
        else (
            "write_file",
            {"file_path": "/notes/summary.md", "content": "Revised explanation"},
            "Save Revised explanation in a new artifact named summary.md.",
        )
    )
    messages, model = await _run_script(
        session_factory, project_id, prompt, [(name, arguments)]
    )
    saved = await service.read_by_filename(project_id, "summary.md")
    assert saved.content == "Revised explanation"
    assert messages[0].artifact["artifact_id"] == str(saved.id)
    if original is not None:
        assert saved.id == original.id
    assert "explicitly asks" in model._descriptions[name]
