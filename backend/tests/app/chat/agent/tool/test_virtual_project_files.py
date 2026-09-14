"""Exercise application filesystem tools against project storage and source services."""

from datetime import UTC, datetime
import json

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.arxiv.research import ArxivReadWindow
from app.chat.agent.project_files import build_project_backend
from app.chat.agent.filesystem_tools import build_pdf_chat_filesystem
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.context.types import PdfChatModelCallContext
from app.chat.virtual_paths import document_virtual_path, external_virtual_path
from app.core.config import get_settings
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourcePreferenceSource,
)
from app.projects.artifacts import ProjectArtifactService
from app.settings.external_sources import ExternalSourceSettingsService
from doc_processing.arxiv.research import ArxivMetadataResult, ArxivRenderer
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
)
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


class ArticleService:
    """External boundary fixture with recorded explicit reads."""

    def __init__(self):
        self.reads = []

    async def search(self, query):
        return (
            ArxivMetadataResult(
                versioned_arxiv_id="2012.40076v2",
                title="A useful article",
                authors=("Author",),
                abstract="A roadmap for exact proofs.",
                categories=("math.CT",),
                published=datetime(2024, 1, 1, tzinfo=UTC),
                updated=datetime(2024, 1, 1, tzinfo=UTC),
                canonical_abstract_url="https://arxiv.org/abs/2012.40076v2",
            ),
        )

    async def read_current(self, reference, *, start_line, limit):
        self.reads.append((reference, start_line, limit))
        lines = ["Article heading", "External roadmap", "Exact proof", "Last line"]
        text = "\n".join(lines[start_line - 1 : start_line - 1 + limit])
        end = min(start_line - 1 + limit, len(lines))
        return ArxivReadWindow(
            versioned_arxiv_id="2012.40076v2",
            title="A useful article",
            renderer=ArxivRenderer.ar5iv,
            converter_fingerprint="fixture",
            fetched_at=datetime(2024, 1, 1, tzinfo=UTC),
            text=text,
            canonical_text=text,
            next_line=end + 1 if end < len(lines) else None,
        )


async def run_tools(session_factory, project_id, calls, *, backend=None, service=None):
    backend = backend or build_project_backend(session_factory, get_settings(), service)
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": name, "args": args, "id": str(index)}]
            )
            for index, (name, args) in enumerate(calls)
        ]
        + [AIMessage(content="Done")]
    )
    graph = create_agent(
        model=model,
        tools=build_pdf_chat_tools(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
            arxiv_research_service=service,
        ),
        middleware=[
            build_pdf_chat_filesystem(backend=backend, session_factory=session_factory)
        ],
        context_schema=PdfChatModelCallContext,
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Work with project files")]},
        {"recursion_limit": 100},
        context=_pdf_chat_model_call_context(project_id=str(project_id)),
    )
    return [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ], result


async def test_application_tools_read_sources_create_list_edit_and_overwrite_notes(
    session_factory, app_factory
):
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown="Paper heading\nPDF roadmap\nThird line\n",
    )
    service = ArticleService()
    document_path = document_virtual_path(document_id)
    external_path = external_virtual_path("arxiv", "2012.40076v2")
    messages, state = await run_tools(
        session_factory,
        project_id,
        [
            ("ls", {"path": "/documents/"}),
            ("read_file", {"file_path": document_path, "start_line": 2, "limit": 1}),
            ("search_arxiv", {"query": "roadmap"}),
            ("ls", {"path": "/"}),
            ("read_file", {"file_path": external_path, "start_line": 2, "limit": 2}),
            (
                "write_file",
                {
                    "file_path": "/notes/roadmap.md",
                    "content": "# My roadmap\nDraft next step",
                },
            ),
            ("ls", {"path": "/notes/"}),
            (
                "edit_file",
                {
                    "file_path": "/notes/roadmap.md",
                    "old_string": "Draft",
                    "new_string": "Verified",
                },
            ),
            ("read_file", {"file_path": "/notes/roadmap.md"}),
            (
                "write_file",
                {"file_path": "/notes/roadmap.md", "content": "Replacement roadmap"},
            ),
        ],
        service=service,
    )

    assert all(message.status == "success" for message in messages)
    assert document_path in messages[0].content
    assert (
        "PDF roadmap" in messages[1].content
        and "Paper heading" not in messages[1].content
    )
    assert "next_line=3" in messages[1].content
    assert json.loads(messages[2].content)["results"][0]["file_path"] == external_path
    assert "/documents/" in messages[3].content
    assert "/notes/" in messages[3].content
    assert "/external/" not in messages[3].content
    assert (
        "External roadmap" in messages[4].content
        and "Article heading" not in messages[4].content
    )
    assert service.reads == [("2012.40076v2", 2, 2)]
    assert "/notes/roadmap.md" in messages[6].content
    assert "Verified next step" in messages[8].content
    assert "/notes/roadmap.md" not in state["files"]
    saved = await ProjectArtifactService(session_factory).list(project_id)
    assert [item.filename for item in saved.items] == ["roadmap.md"]
    artifact = await ProjectArtifactService(session_factory).read(
        project_id, saved.items[0].id
    )
    assert artifact.content == "Replacement roadmap"


async def test_shared_backend_enforces_project_scope_and_readonly_flat_collections(
    session_factory, app_factory
):
    first_project, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown="Private paper"
    )
    second_project = await app_factory.create_project()
    backend = build_project_backend(session_factory, get_settings())
    await run_tools(
        session_factory,
        first_project,
        [
            (
                "write_file",
                {"file_path": "/notes/roadmap.md", "content": "First project"},
            ),
        ],
        backend=backend,
    )
    document_path = document_virtual_path(document_id)
    messages, _ = await run_tools(
        session_factory,
        second_project,
        [
            ("ls", {"path": "/documents/"}),
            ("read_file", {"file_path": document_path}),
            ("read_file", {"file_path": "/notes/roadmap.md"}),
            ("write_file", {"file_path": document_path, "content": "Forbidden"}),
            (
                "edit_file",
                {
                    "file_path": "/external/arxiv/2012.40076v2.md",
                    "old_string": "a",
                    "new_string": "b",
                },
            ),
            (
                "write_file",
                {"file_path": "/notes/nested/roadmap.md", "content": "Nested"},
            ),
            ("write_file", {"file_path": "/notes/script.py", "content": "No"}),
            (
                "write_file",
                {"file_path": "/notes/../documents/overwrite.md", "content": "No"},
            ),
            (
                "write_file",
                {"file_path": "/notes/roadmap.md", "content": "Second project"},
            ),
            (
                "edit_file",
                {
                    "file_path": "/notes/roadmap.md",
                    "old_string": "absent",
                    "new_string": "new",
                },
            ),
        ],
        backend=backend,
    )
    assert document_path not in messages[0].content
    assert all(message.status == "error" for message in messages[1:8])
    assert messages[8].status == "success"
    assert messages[9].status == "error"
    service = ProjectArtifactService(session_factory)
    assert (
        await service.read_by_filename(first_project, "roadmap.md")
    ).content == "First project"
    assert (
        await service.read_by_filename(second_project, "roadmap.md")
    ).content == "Second project"


async def test_external_reads_check_enabled_sources_without_crawling(
    session_factory, app_factory
):
    project_id = await app_factory.create_project()
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.ARXIV, enabled=False
        )
    service = ArticleService()
    messages, _ = await run_tools(
        session_factory,
        project_id,
        [
            (
                "read_file",
                {"file_path": external_virtual_path("arxiv", "2012.40076v2")},
            ),
            (
                "ls",
                {"path": "/external/"},
            ),
        ],
        service=service,
    )
    assert messages[0].status == "error" and "disabled" in messages[0].content
    assert messages[1].status == "error"
    assert "search_external_sources" in messages[1].content
    assert "search_arxiv" in messages[1].content
    assert service.reads == []


async def test_external_inventory_is_unavailable_and_known_local_paths_read_directly(
    session_factory, app_factory
):
    project_id = await app_factory.create_project()
    async with session_factory() as session:
        session.add(
            ExternalSourceDocument(
                source="nlab",
                source_key="pages/synthetic-fixture-concept.md",
                title="Synthetic fixture concept",
                canonical_url="https://ncatlab.org/nlab/show/synthetic+fixture+concept",
                markdown="Local article heading\nExact local passage\nContinuation",
            )
        )
        await session.commit()
    file_path = external_virtual_path("nlab", "synthetic fixture concept")
    messages, _ = await run_tools(
        session_factory,
        project_id,
        [
            ("ls", {"path": path})
            for path in ("/external", "/external/", "/external/nlab/", file_path)
        ]
        + [("read_file", {"file_path": file_path, "start_line": 2, "limit": 1})],
    )
    for message in messages[:-1]:
        assert message.status == "error"
        assert "search_external_sources" in message.content
        assert "search_arxiv" in message.content
        assert "Exact local passage" not in message.content
    assert messages[-1].status == "success"
    assert "Exact local passage" in messages[-1].content
    assert "Local article heading" not in messages[-1].content
    assert "next_line=3" in messages[-1].content


def test_external_paths_preserve_encoded_references():
    from app.chat.virtual_paths import parse_external_path

    path = external_virtual_path("nlab", "higher/category #1")
    assert path == "/external/nlab/higher%2Fcategory%20%231.md"
    assert parse_external_path(path.removeprefix("/external")) == (
        "nlab",
        "higher/category #1",
    )
