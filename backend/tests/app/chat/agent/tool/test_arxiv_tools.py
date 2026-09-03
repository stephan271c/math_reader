from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

import pytest
from langchain.tools import ToolRuntime
from pydantic import ValidationError

from app.arxiv.research import (
    ArxivHtmlResponseError,
    ArxivHtmlUnavailableError,
    ArxivMetadataResponseError,
    ArxivMetadataUnavailableError,
    ArxivRendererIdentityError,
    ArxivResearchRateLimitedError,
    ArxivResearchServiceError,
    ArxivResponseTooLargeError,
    ArxivReadWindow,
)
from app.chat.agent.tool.arxiv import arxiv_read_impl, arxiv_search_impl
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.core.config import get_settings
from doc_processing.arxiv.research import (
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
)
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

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        offset: int,
        limit: int,
    ) -> ArxivReadWindow:
        self.read_args = (versioned_arxiv_id, offset, limit)
        return ArxivReadWindow(
            versioned_arxiv_id="2012.40076v2",
            title="Exact Paper",
            renderer=ArxivRenderer.ar5iv,
            content_hash="a" * 64,
            converter_fingerprint="test-converter-v1",
            fetched_at=datetime(2024, 2, 3, tzinfo=UTC),
            text="00002 | ## Main theorem\n00003 | Exact $x+y$ window.",
            canonical_text="## Main theorem\nExact $x+y$ window.",
            next_offset=4,
        )


class _FailingService:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        del query
        raise self.error

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        offset: int,
        limit: int,
    ) -> ArxivReadWindow:
        del versioned_arxiv_id, offset, limit
        raise self.error


def _tool_call(tool_name: str) -> dict[str, object]:
    runtime = ToolRuntime(
        state={},
        context=None,
        config={},
        stream_writer=lambda _: None,
        tool_call_id=f"call-{tool_name}",
        store=None,
    )
    args: dict[str, object] = {"runtime": runtime}
    if tool_name == "arxiv_search":
        args["query"] = "derived categories"
    else:
        args["versioned_arxiv_id"] = "2012.40076v2"
    return {
        "name": tool_name,
        "args": args,
        "id": f"call-{tool_name}",
        "type": "tool_call",
    }


async def test_arxiv_search_content_and_artifact_have_deliberate_shapes() -> None:
    service = _Service()
    content, artifact = await arxiv_search_impl(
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
                "versioned_arxiv_id": "2012.40076v2",
                "title": "Exact Paper",
                "authors": ["Zara Fixture", "Niko Example"],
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
        "source",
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
        versioned_arxiv_id="2012.40076v2",
        offset=2,
        limit=900,
    )

    assert service.read_args == ("2012.40076v2", 2, 900)
    assert content == {
        "title": "Exact Paper",
        "text": "00002 | ## Main theorem\n00003 | Exact $x+y$ window.",
        "next_offset": 4,
    }
    assert artifact["entries"][0]["exact_model_visible_text"] == content["text"]
    assert artifact["entries"][0]["display_markdown"] == (
        "## Main theorem\nExact $x+y$ window."
    )
    assert artifact["entries"][0]["source"] == "arxiv"
    assert artifact["entries"][0]["canonical_url"] == (
        "https://arxiv.org/abs/2012.40076v2"
    )


@pytest.mark.parametrize(
    ("tool_name", "error", "guidance"),
    (
        (
            "arxiv_search",
            ArxivResearchRateLimitedError(60),
            "rate limited",
        ),
        (
            "arxiv_search",
            ArxivMetadataUnavailableError("secret metadata URL"),
            "metadata is temporarily unavailable",
        ),
        (
            "arxiv_search",
            ArxivMetadataResponseError("secret upstream body"),
            "metadata is temporarily unavailable",
        ),
        (
            "arxiv_search",
            ArxivResearchServiceError("secret transport details"),
            "temporarily unavailable",
        ),
        (
            "arxiv_search",
            ArxivResponseTooLargeError("secret response limit"),
            "safe size limit",
        ),
        (
            "arxiv_read",
            ArxivHtmlUnavailableError(
                ((ArxivRenderer.official, "secret renderer URL"),)
            ),
            "HTML is unavailable",
        ),
        (
            "arxiv_read",
            ArxivHtmlResponseError("secret renderer body"),
            "HTML is unavailable",
        ),
        (
            "arxiv_read",
            ArxivHtmlConversionError("secret converted payload"),
            "HTML is unavailable",
        ),
        (
            "arxiv_read",
            ArxivRendererIdentityError("secret redirect URL"),
            "could not be verified",
        ),
        (
            "arxiv_read",
            ArxivResearchContractError("secret line-window payload"),
            "request is invalid",
        ),
    ),
)
async def test_registered_arxiv_tools_return_sanitized_recoverable_errors(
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
    arxiv_tool = next(tool for tool in tools if tool.name == tool_name)

    expected_error = (
        ModelToolInputError
        if isinstance(error, ArxivResearchContractError)
        else ModelToolUnavailableError
    )
    with pytest.raises(expected_error) as exc_info:
        await arxiv_tool.ainvoke(_tool_call(tool_name))  # type: ignore[arg-type]

    message = str(exc_info.value)
    assert guidance in message
    assert "secret" not in message
    assert len(message) <= 180


async def test_registered_arxiv_read_rejects_schema_invalid_input(
    session_factory,
) -> None:
    tools = build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        arxiv_research_service=_Service(),  # type: ignore[arg-type]
    )
    arxiv_read = next(tool for tool in tools if tool.name == "arxiv_read")
    tool_call = _tool_call("arxiv_read")
    args = tool_call["args"]
    assert isinstance(args, dict)
    args["versioned_arxiv_id"] = "https://arxiv.org/abs/2012.40076"

    with pytest.raises(ValidationError):
        await arxiv_read.ainvoke(tool_call)  # type: ignore[arg-type]


@pytest.mark.parametrize("error", (RuntimeError("defect"), asyncio.CancelledError()))
async def test_registered_arxiv_tools_do_not_hide_unexpected_or_cancelled_errors(
    session_factory,
    error: BaseException,
) -> None:
    tools = build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        arxiv_research_service=_FailingService(error),  # type: ignore[arg-type]
    )
    arxiv_tool = next(tool for tool in tools if tool.name == "arxiv_read")

    with pytest.raises(
        type(error), match="defect" if isinstance(error, RuntimeError) else None
    ):
        await arxiv_tool.ainvoke(_tool_call("arxiv_read"))  # type: ignore[arg-type]
