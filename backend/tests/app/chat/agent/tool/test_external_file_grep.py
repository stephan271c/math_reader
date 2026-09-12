"""External grep coverage through the native filesystem tool formatter."""

from uuid import uuid4
from urllib.parse import quote_plus

from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from app.chat.agent.external_source_authorization import (
    ExternalSourceAuthorizationSnapshot,
)
from app.chat.agent.project_files import build_project_backend
from app.chat.agent.project_files import backends as project_backends
from app.chat.agent.project_files.provenance import capture_file_artifacts
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.context.types import PdfChatModelCallContext
from app.chat.project_external_files import known_external_files
from app.chat.virtual_paths import external_virtual_path
from app.core.config import get_settings
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourcePreferenceSource,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
)
from app.settings.external_sources import ExternalSourceSettingsService
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
)
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.safety import deny_network


async def _native_tools(backend, context, calls, *, tools=()):
    graph = create_agent(
        model=ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": name, "args": args, "id": str(index)}],
                )
                for index, (name, args) in enumerate(calls)
            ]
            + [AIMessage(content="Done")]
        ),
        tools=tools,
        middleware=[
            FilesystemMiddleware(
                backend=backend,
                tools=["ls", "read_file", "write_file", "grep"],
            )
        ],
        context_schema=PdfChatModelCallContext,
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Search known sources")]},
        {"recursion_limit": 100},
        context=context,
    )
    return [item for item in result["messages"] if isinstance(item, ToolMessage)]


@pytest.fixture
def enabled_external_sources(monkeypatch):
    async def authorization(_session_factory):
        return ExternalSourceAuthorizationSnapshot(
            enabled_sources=frozenset(ExternalSourcePreferenceSource)
        )

    monkeypatch.setattr(
        "app.chat.agent.project_files.backends.load_external_source_authorization",
        authorization,
    )


async def test_unread_known_source_does_not_claim_complete_no_match(
    enabled_external_sources,
):
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    known_external_files(context).remember("arxiv", "2012.40076v2", "Known article")
    messages = await _native_tools(
        build_project_backend(None, get_settings()),
        context,
        [
            ("ls", {"path": "/external/"}),
            (
                "grep",
                {
                    "path": external_virtual_path("arxiv", "2012.40076v2"),
                    "pattern": "distinctive phrase",
                    "output_mode": "content",
                },
            ),
        ],
    )
    assert "2012.40076v2" in messages[0].content
    assert messages[1].status == "error"
    assert "unavailable" in messages[1].content.lower()
    assert "No matches found" not in messages[1].content


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_discovered_local_article_grep_uses_full_current_text_without_read_cache(
    session_factory, app_factory, monkeypatch, source
):
    deny_network(monkeypatch, allow_loopback=True)
    phrase = "A distinctive literal [proof].*"
    lines = [
        "# Local article",
        *[f"Context line {number}" for number in range(1, 31)],
        phrase,
    ]
    markdown = "\n".join(lines)
    reference = {
        "nlab": "higher/category #1",
        "stacks": "chapter.tex",
        "wikipedia": "Local article",
    }[source]
    source_key = {
        "nlab": "pages/fixture.md",
        "stacks": reference,
        "wikipedia": "Local_article",
    }[source]
    canonical_url = {
        "nlab": "https://ncatlab.org/nlab/show/" + quote_plus(reference),
        "stacks": "https://stacks.math.columbia.edu/",
        "wikipedia": "https://en.wikipedia.org/wiki/Local_article",
    }[source]
    document = ExternalSourceDocument(
        source=source,
        source_key=source_key,
        title="Local article",
        canonical_url=canonical_url,
        markdown=markdown,
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource(source), enabled=True
        )

    # Exercise real discovery registration and canonical reads. Only retrieval
    # ranking is fixed, so finding line 32 requires the actual stored Markdown.
    async def discover(_self, *_args, **_kwargs):
        return [
            ExternalSourceSearchResult(
                source=ExternalSource(source),
                source_rank=1,
                match_kind=ExternalSourceMatchKind.EXACT_TITLE,
                source_key=source_key,
                section_tag=None,
                title=document.title,
                canonical_url=canonical_url,
                chunk_key="heading",
                section_keys=(),
                kind="paragraph",
                heading_path=(),
                offset=1,
                canonical_text=lines[0],
                model_text=lines[0],
                display_markdown=lines[0],
                start_offset=0,
                end_offset=len(lines[0]),
                canonical_source_length=len(markdown),
            )
        ]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", discover)
    context = _pdf_chat_model_call_context(
        project_id=str(await app_factory.create_project())
    )
    path = external_virtual_path(source, reference)
    grep = ("grep", {"path": path, "pattern": phrase, "output_mode": "content"})
    backend = build_project_backend(session_factory, get_settings())
    messages = await _native_tools(
        backend,
        context,
        [
            (
                "search_external_sources",
                {"query": "Local article", "sources": [source]},
            ),
            grep,
        ]
        + [
            ("read_file", {"file_path": path, "offset": offset, "limit": 1})
            for offset in range(9)
        ]
        + [grep, ("grep", {"path": path, "pattern": "Absent phrase"})],
        tools=build_pdf_chat_tools(
            session_factory=session_factory,
            settings=get_settings(),
            embedding_runtime=StubEmbeddingRuntime(),
        ),
    )
    assert all(message.status == "success" for message in messages)
    assert messages[1].content == messages[-2].content == f"{path}:\n  32: {phrase}"
    assert messages[-1].content == "No matches found"
    assert not known_external_files(context).files[path].windows

    # Search follows current canonical storage and emits no read receipt.
    async with session_factory() as session:
        stored = await session.get(ExternalSourceDocument, document.id)
        stored.markdown = "Updated article\n" + phrase
        await session.commit()
    with capture_file_artifacts() as receipts:
        [updated] = await _native_tools(backend, context, [grep])
    assert updated.content == f"{path}:\n  2: {phrase}"
    assert receipts == []
    assert updated.artifact is None


async def test_mixed_external_coverage_keeps_matches_and_respects_scopes(
    session_factory, app_factory, monkeypatch
):
    deny_network(monkeypatch, allow_loopback=True)
    project_id = await app_factory.create_project()
    context = _pdf_chat_model_call_context(project_id=str(project_id))
    registry = known_external_files(context)
    registry.remember("nlab", "missing", "Missing local text")
    registry.remember("nlab", "available", "Available local article")
    registry.remember(
        "arxiv",
        "2012.40076v2",
        "Partial article",
        start_line=17,
        text="needle from read\nneedle overlap",
    )
    registry.remember(
        "arxiv", "2012.40076v2", "Partial article", start_line=18, text="needle overlap"
    )
    async with session_factory() as session:
        session.add_all(
            [
                ExternalSourceDocument(
                    source="nlab",
                    source_key=reference,
                    title=reference,
                    canonical_url="https://ncatlab.org/nlab/show/" + reference,
                    markdown=markdown,
                    sections=[],
                )
                for reference, markdown in (
                    ("available", "Heading\nneedle in local article\nneedle later"),
                    ("unknown", "needle in undiscovered article"),
                )
            ]
        )
        await session.commit()
    backend = build_project_backend(session_factory, get_settings())
    messages = await _native_tools(
        backend,
        context,
        [
            (
                "grep",
                {"pattern": "needle", "path": "/external/", "output_mode": "content"},
            ),
            (
                "grep",
                {
                    "pattern": "needle",
                    "path": "/external/nlab/",
                    "glob": "available.md",
                    "output_mode": "count",
                },
            ),
            (
                "grep",
                {
                    "pattern": "needle",
                    "path": "/external/",
                    "output_mode": "content",
                    "max_count": 1,
                },
            ),
            (
                "grep",
                {
                    "pattern": "absent",
                    "path": external_virtual_path("arxiv", "2012.40076v2"),
                },
            ),
            (
                "grep",
                {"pattern": "needle", "path": external_virtual_path("nlab", "unknown")},
            ),
            (
                "grep",
                {
                    "pattern": "needle",
                    "path": external_virtual_path("nlab", "available"),
                    "output_mode": "content",
                    "max_count": 1,
                },
            ),
            (
                "grep",
                {"pattern": "needle", "path": external_virtual_path("nlab", "missing")},
            ),
        ],
    )
    assert messages[0].status == "error"
    assert "local text unavailable" in messages[0].content
    assert "only retained read windows were searched" in messages[0].content
    assert (
        "/external/nlab/available.md:\n  2: needle in local article"
        in messages[0].content
    )
    assert (
        "/external/arxiv/2012.40076v2.md:\n  17: needle from read"
        in messages[0].content
    )
    assert messages[0].content.count("needle overlap") == 1
    assert "unknown" not in messages[0].content
    assert messages[1].status == "success"
    assert "/external/nlab/available.md: 2" in messages[1].content
    assert "incomplete" not in messages[1].content.lower()
    assert messages[2].status == "error"
    assert "Incomplete coverage" in messages[2].content
    assert "maximum match count" in messages[2].content
    assert "needle in local article" in messages[2].content
    assert "needle later" not in messages[2].content
    assert messages[3].status == "error"
    assert "only retained read windows" in messages[3].content
    assert "No matches found" not in messages[3].content
    assert messages[4].content == "No matches found"
    assert messages[5].status == "success"
    assert "maximum match count" in messages[5].content
    assert "needle later" not in messages[5].content
    assert messages[6].status == "error"
    assert "local text unavailable" in messages[6].content
    assert "No matches found" not in messages[6].content

    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.NLAB, enabled=False
        )
    [disabled] = await _native_tools(
        backend, context, [("grep", {"pattern": "needle", "path": "/external/nlab/"})]
    )
    assert disabled.content == "No matches found"


async def test_grep_scope_survives_discovery_during_local_read(
    session_factory, app_factory, monkeypatch
):
    deny_network(monkeypatch, allow_loopback=True)
    context = _pdf_chat_model_call_context(
        project_id=str(await app_factory.create_project())
    )
    registry = known_external_files(context)
    registry.remember("nlab", "available", "Known before grep")
    async with session_factory() as session:
        session.add(
            ExternalSourceDocument(
                source="nlab",
                source_key="available",
                title="Available",
                canonical_url="https://ncatlab.org/nlab/show/available",
                markdown="needle in available text",
                sections=[],
            )
        )
        await session.commit()

    read_local = project_backends.read_local_source_markdown

    async def discover_during_read(**kwargs):
        text = await read_local(**kwargs)
        registry.remember("arxiv", "2012.40076v2", "Discovered during grep")
        return text

    monkeypatch.setattr(
        project_backends, "read_local_source_markdown", discover_during_read
    )
    [result] = await _native_tools(
        build_project_backend(session_factory, get_settings()),
        context,
        [
            (
                "grep",
                {"pattern": "needle", "path": "/external/", "output_mode": "content"},
            )
        ],
    )
    assert result.status == "success"
    assert (
        result.content == "/external/nlab/available.md:\n  1: needle in available text"
    )
    assert external_virtual_path("arxiv", "2012.40076v2") in registry.files
