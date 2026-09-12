from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from langchain.tools import ToolRuntime
from pydantic import ValidationError

from app.arxiv.research import (
    ArxivHtmlResponseError,
    ArxivHtmlUnavailableError,
    ArxivMetadataResponseError,
    ArxivMetadataUnavailableError,
    ArxivRendererIdentityError,
    ArxivReadPositionError,
    ArxivResearchRateLimitedError,
    ArxivResearchServiceError,
    ArxivResponseTooLargeError,
    ArxivReadWindow,
)
from app.chat.agent.tool.arxiv import arxiv_read_impl, search_arxiv_impl
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.registration import (
    build_pdf_chat_tools,
    canonicalize_pdf_chat_tool_input,
)
from app.chat.agent.project_files.source_reader import read_external_file
from app.core.config import get_settings
from doc_processing.arxiv.research import (
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
)
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


class _Service:
    def __init__(self) -> None:
        self.search_query: ArxivSearchQuery | None = None
        self.read_args: tuple[object, ...] | None = None

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        self.search_query = query
        return (
            ArxivMetadataResult(
                versioned_arxiv_id="2012.40076v2",
                title="Exact Paper",
                authors=("Ada Example", "Emmy Fixture"),
                abstract="Exact abstract with $x$.",
                categories=("math.CT",),
                published=datetime(2024, 1, 2, tzinfo=UTC),
                updated=datetime(2024, 2, 3, tzinfo=UTC),
                canonical_abstract_url="https://arxiv.org/abs/2012.40076v2",
            ),
        )

    async def read_current(
        self,
        reference: str,
        *,
        offset: int,
        limit: int,
    ) -> ArxivReadWindow:
        self.read_args = (reference, offset, limit)
        return ArxivReadWindow(
            versioned_arxiv_id="2012.40076v2",
            title="Exact Paper",
            renderer=ArxivRenderer.ar5iv,
            content_hash="a" * 64,
            converter_fingerprint="test-converter-v1",
            fetched_at=datetime(2024, 2, 3, tzinfo=UTC),
            text="## Main theorem\nExact $x+y$ window.",
            canonical_text="## Main theorem\nExact $x+y$ window.",
            next_offset=4,
        )


class _FailingService:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        del query
        raise self.error

    async def read_current(
        self,
        reference: str,
        *,
        offset: int,
        limit: int,
    ) -> ArxivReadWindow:
        del reference, offset, limit
        raise self.error


def _tool_call(tool_name: str) -> dict[str, object]:
    runtime = ToolRuntime(
        state={},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
        config={},
        stream_writer=lambda _: None,
        tool_call_id=f"call-{tool_name}",
        store=None,
    )
    args: dict[str, object] = {"runtime": runtime}
    if tool_name == "search_arxiv":
        args["query"] = "derived categories"
    else:
        args["source"] = "arxiv"
        args["reference"] = "2012.40076v1"
    return {
        "name": tool_name,
        "args": args,
        "id": f"call-{tool_name}",
        "type": "tool_call",
    }


async def test_search_arxiv_content_and_artifact_have_deliberate_shapes() -> None:
    service = _Service()
    content, artifact = await search_arxiv_impl(
        service=service,  # type: ignore[arg-type]
        query="adjunction",
        authors=("Fixture Author",),
        categories=("math.CT",),
        submitted_from=date(2024, 1, 1),
        submitted_until=date(2024, 12, 31),
    )

    assert service.search_query == ArxivSearchQuery(
        "adjunction",
        authors=("Fixture Author",),
        categories=("math.CT",),
        submitted_from=date(2024, 1, 1),
        submitted_until=date(2024, 12, 31),
        limit=5,
    )
    assert content == {
        "results": [
            {
                "source": "arxiv",
                "reference": "2012.40076v2",
                "file_path": "/external/arxiv/2012.40076v2.md",
                "title": "Exact Paper",
                "authors": ["Ada Example", "Emmy Fixture"],
                "abstract": "Exact abstract with $x$.",
                "categories": ["math.CT"],
                "published": "2024-01-02T00:00:00+00:00",
                "updated": "2024-02-03T00:00:00+00:00",
            }
        ]
    }
    assert artifact == {
        "entries": [
            {
                "source": "arxiv",
                "article_id": "2012.40076v2",
                "upstream_source_key": "2012.40076v2",
                "title": "Exact Paper",
                "canonical_url": "https://arxiv.org/abs/2012.40076v2",
                "section_label_or_tag": None,
                "exact_model_visible_text": "Exact abstract with $x$.",
                "canonical_text": "Exact abstract with $x$.",
                "display_markdown": "Exact abstract with $x$.",
                "result_kind": "search",
                "renderer": None,
            }
        ]
    }
    forbidden_model_keys = {
        "versioned_arxiv_id",
        "upstream_source_key",
        "section_label_or_tag",
        "result_kind",
        "renderer_url",
        "score",
    }
    assert forbidden_model_keys.isdisjoint(content["results"][0])


async def test_arxiv_read_persists_exact_model_visible_window_and_renderer() -> None:
    service = _Service()
    content, artifact = await arxiv_read_impl(
        service=service,  # type: ignore[arg-type]
        reference="2012.40076v1",
        offset=2,
        limit=900,
    )

    assert service.read_args == ("2012.40076v1", 2, 900)
    assert content == {
        "source": "arxiv",
        "title": "Exact Paper",
        "text": "## Main theorem\nExact $x+y$ window.",
        "next_offset": 4,
    }
    assert artifact["kind"] == "external"
    assert artifact["entries"][0]["exact_model_visible_text"] == content["text"]
    assert artifact["entries"][0]["display_markdown"] == (
        "## Main theorem\nExact $x+y$ window."
    )
    assert artifact["entries"][0]["source"] == "arxiv"
    assert artifact["entries"][0]["article_id"] == "2012.40076v2"
    assert artifact["entries"][0]["renderer"] == "ar5iv"
    assert artifact["entries"][0]["canonical_url"] == (
        "https://arxiv.org/abs/2012.40076v2"
    )


async def test_arxiv_read_preserves_blank_line_evidence_and_continuation() -> None:
    class BlankLineService(_Service):
        async def read_current(
            self,
            reference: str,
            *,
            offset: int,
            limit: int,
        ) -> ArxivReadWindow:
            result = await super().read_current(reference, offset=offset, limit=limit)
            return replace(result, text="", canonical_text="", next_offset=3)

    content, artifact = await arxiv_read_impl(
        service=BlankLineService(),  # type: ignore[arg-type]
        reference="2012.40076",
        offset=2,
        limit=1,
    )

    assert content == {
        "source": "arxiv",
        "title": "Exact Paper",
        "text": "",
        "next_offset": 3,
    }
    assert artifact["kind"] == "external"
    entry = artifact["entries"][0]
    assert entry["exact_model_visible_text"] == ""
    assert entry["canonical_text"] == ""
    assert entry["display_markdown"] == "(Blank source lines)"
    assert entry["article_id"] == "2012.40076v2"


@pytest.mark.parametrize(
    ("tool_name", "error", "guidance"),
    (
        (
            "search_arxiv",
            ArxivResearchRateLimitedError(60),
            "rate limited",
        ),
        (
            "search_arxiv",
            ArxivMetadataUnavailableError("secret metadata URL"),
            "metadata is temporarily unavailable",
        ),
        (
            "search_arxiv",
            ArxivMetadataResponseError("secret upstream body"),
            "metadata is temporarily unavailable",
        ),
        (
            "search_arxiv",
            ArxivResearchServiceError("secret transport details"),
            "temporarily unavailable",
        ),
        (
            "search_arxiv",
            ArxivResponseTooLargeError("secret response limit"),
            "safe size limit",
        ),
        (
            "read_source",
            ArxivMetadataUnavailableError("secret metadata URL"),
            "metadata is temporarily unavailable",
        ),
        (
            "read_source",
            ArxivMetadataResponseError("secret metadata body"),
            "metadata is temporarily unavailable",
        ),
        (
            "read_source",
            ArxivHtmlUnavailableError(
                ((ArxivRenderer.official, "secret renderer URL"),)
            ),
            "paper text is unavailable",
        ),
        (
            "read_source",
            ArxivHtmlResponseError("secret renderer body"),
            "paper text is unavailable",
        ),
        (
            "read_source",
            ArxivHtmlConversionError("secret converted payload"),
            "paper text is unavailable",
        ),
        (
            "read_source",
            ArxivRendererIdentityError("secret redirect URL"),
            "could not be verified",
        ),
        (
            "read_source",
            ArxivResearchContractError("secret line-window payload"),
            "request is invalid",
        ),
        (
            "read_source",
            ArxivReadPositionError(
                "arXiv offset 4 is beyond the paper. Choose a one-based offset "
                "from 1 to 3, or restart at 1."
            ),
            "from 1 to 3",
        ),
    ),
)
async def test_arxiv_search_and_virtual_reader_return_sanitized_recoverable_errors(
    session_factory,
    tool_name: str,
    error: BaseException,
    guidance: str,
) -> None:
    tools = build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        arxiv_research_service=_FailingService(error),  # type: ignore[arg-type]
    )

    expected_error = (
        ModelToolInputError
        if isinstance(error, ArxivResearchContractError)
        else ModelToolUnavailableError
    )
    with pytest.raises(expected_error) as exc_info:
        if tool_name == "search_arxiv":
            arxiv_tool = next(tool for tool in tools if tool.name == tool_name)
            await arxiv_tool.ainvoke(_tool_call(tool_name))
        else:
            await read_external_file(
                session_factory=session_factory,
                settings=get_settings(),
                arxiv_research_service=_FailingService(error),
                context=_pdf_chat_model_call_context(project_id=str(uuid4())),
                source="arxiv",
                reference="2012.40076v1",
                offset=1,
                limit=200,
            )

    message = str(exc_info.value)
    assert guidance in message
    assert "secret" not in message
    assert len(message) <= 180


def test_legacy_arxiv_source_read_rejects_schema_invalid_input() -> None:
    with pytest.raises(ValidationError):
        canonicalize_pdf_chat_tool_input(
            tool_name="read_source",
            tool_input={"source": "arxiv", "reference": "2012.40076v1", "offset": 0},
        )


@pytest.mark.parametrize("error", (RuntimeError("defect"), asyncio.CancelledError()))
async def test_virtual_arxiv_reader_does_not_hide_unexpected_or_cancelled_errors(
    session_factory,
    error: BaseException,
) -> None:
    with pytest.raises(
        type(error), match="defect" if isinstance(error, RuntimeError) else None
    ):
        await read_external_file(
            session_factory=session_factory,
            settings=get_settings(),
            arxiv_research_service=_FailingService(error),
            context=_pdf_chat_model_call_context(project_id=str(uuid4())),
            source="arxiv",
            reference="2012.40076v1",
            offset=1,
            limit=200,
        )
