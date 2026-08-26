from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain.tools import ToolRuntime
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.runtime import Runtime

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.external_source_authorization import (
    ExternalSourceToolAuthorizationMiddleware,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.core.config import get_settings
from app.external_sources.errors import (
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.models import ExternalSourcePreferenceSource
from app.settings.external_sources import ExternalSourceSettingsService
from tests.app.chat_agent_helpers import (
    EchoChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


ALL_DOMAIN_TOOLS = {
    "list_project_documents",
    "retrieve_project_context",
    "statement_search",
    "read_file",
    "external_source_search",
    "external_source_fetch",
    "arxiv_search",
    "arxiv_read",
}
CORE_TOOLS = {
    "list_project_documents",
    "retrieve_project_context",
    "statement_search",
    "read_file",
}


async def _set_enabled(session_factory, *enabled: str) -> None:
    enabled_set = set(enabled)
    async with session_factory() as session:
        service = ExternalSourceSettingsService(session)
        for source in ExternalSourcePreferenceSource:
            await service.update(source, enabled=source.value in enabled_set)


def _tools(session_factory, *, arxiv_research_service=None):
    return build_pdf_chat_tools(
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
        arxiv_research_service=arxiv_research_service,
    )


async def _visible_tools(session_factory):
    middleware = ExternalSourceToolAuthorizationMiddleware(
        session_factory=session_factory
    )
    request = ModelRequest(
        model=EchoChatModel(),
        messages=[],
        runtime=Runtime(context=None),
        tools=_tools(session_factory),
    )
    handled_request: ModelRequest | None = None

    async def handle(filtered: ModelRequest) -> ModelResponse:
        nonlocal handled_request
        handled_request = filtered
        return ModelResponse(result=[AIMessage(content="ok")])

    await middleware.awrap_model_call(request, handle)
    assert handled_request is not None
    return handled_request.tools


@pytest.mark.parametrize(
    ("enabled", "expected_names", "expected_labels", "missing_labels"),
    [
        pytest.param(
            ("nlab", "stacks", "wikipedia", "arxiv"),
            ALL_DOMAIN_TOOLS,
            ("nLab", "Stacks Project", "Wikipedia"),
            (),
            id="all-on",
        ),
        pytest.param((), CORE_TOOLS, (), (), id="all-off"),
        pytest.param(
            ("arxiv",),
            CORE_TOOLS | {"arxiv_search", "arxiv_read"},
            (),
            (),
            id="arxiv-only",
        ),
        pytest.param(
            ("nlab",),
            CORE_TOOLS | {"external_source_search", "external_source_fetch"},
            ("nLab",),
            ("Stacks Project", "Wikipedia"),
            id="nlab-only",
        ),
        pytest.param(
            ("stacks",),
            CORE_TOOLS | {"external_source_search", "external_source_fetch"},
            ("Stacks Project",),
            ("nLab", "Wikipedia"),
            id="stacks-only",
        ),
        pytest.param(
            ("wikipedia",),
            CORE_TOOLS | {"external_source_search", "external_source_fetch"},
            ("Wikipedia",),
            ("nLab", "Stacks Project"),
            id="wikipedia-only",
        ),
    ],
)
async def test_model_request_tools_follow_current_preferences(
    session_factory,
    enabled: tuple[str, ...],
    expected_names: set[str],
    expected_labels: tuple[str, ...],
    missing_labels: tuple[str, ...],
) -> None:
    await _set_enabled(session_factory, *enabled)

    visible = await _visible_tools(session_factory)

    assert {tool.name for tool in visible} == expected_names
    local_descriptions = " ".join(
        tool.description
        for tool in visible
        if tool.name in {"external_source_search", "external_source_fetch"}
    )
    for label in expected_labels:
        assert label in local_descriptions
    for label in missing_labels:
        assert label not in local_descriptions


@pytest.mark.parametrize(
    "enabled",
    [
        pytest.param((), id="none"),
        pytest.param(("nlab",), id="nlab"),
        pytest.param(("stacks",), id="stacks"),
        pytest.param(("wikipedia",), id="wikipedia"),
        pytest.param(("nlab", "stacks"), id="nlab-stacks"),
        pytest.param(("nlab", "wikipedia"), id="nlab-wikipedia"),
        pytest.param(("stacks", "wikipedia"), id="stacks-wikipedia"),
        pytest.param(("nlab", "stacks", "wikipedia"), id="all"),
    ],
)
async def test_model_tool_schemas_expose_only_enabled_local_sources(
    session_factory,
    enabled: tuple[str, ...],
) -> None:
    await _set_enabled(session_factory, *enabled)

    visible = await _visible_tools(session_factory)
    local_tools = {
        tool.name: tool
        for tool in visible
        if tool.name in {"external_source_search", "external_source_fetch"}
    }

    if not enabled:
        assert local_tools == {}
        return

    assert set(local_tools) == {"external_source_search", "external_source_fetch"}
    search_parameters = convert_to_openai_tool(local_tools["external_source_search"])[
        "function"
    ]["parameters"]
    fetch_parameters = convert_to_openai_tool(local_tools["external_source_fetch"])[
        "function"
    ]["parameters"]
    assert search_parameters["properties"]["sources"]["items"]["enum"] == list(enabled)
    assert fetch_parameters["properties"]["source"]["enum"] == list(enabled)


async def test_provider_native_dict_tools_are_filtered_and_rewritten(
    session_factory,
) -> None:
    await _set_enabled(session_factory, "nlab")
    middleware = ExternalSourceToolAuthorizationMiddleware(
        session_factory=session_factory
    )
    request = ModelRequest(
        model=EchoChatModel(),
        messages=[],
        runtime=Runtime(context=None),
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "external_source_search",
                    "description": "Search nLab, Stacks Project, and Wikipedia.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "sources": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "enum": ["nlab", "stacks", "wikipedia"],
                                },
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "name": "external_source_fetch",
                "description": "Read nLab, Stacks Project, or Wikipedia.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "enum": ["nlab", "stacks", "wikipedia"],
                        },
                        "article": {"type": "string"},
                    },
                    "required": ["source", "article"],
                },
            },
            {
                "type": "function",
                "function": {"name": "arxiv_search", "description": "Search arXiv."},
            },
            {"name": "read_file", "description": "Read a project file."},
        ],
    )
    captured: list[dict[str, Any]] = []

    async def handle(filtered: ModelRequest) -> ModelResponse:
        captured.extend(filtered.tools)  # type: ignore[arg-type]
        return ModelResponse(result=[AIMessage(content="ok")])

    await middleware.awrap_model_call(request, handle)

    assert [
        tool.get("name") or tool.get("function", {}).get("name") for tool in captured
    ] == ["external_source_search", "external_source_fetch", "read_file"]
    function = captured[0]["function"]
    assert isinstance(function, dict)
    assert "nLab" in function["description"]
    assert "Stacks Project" not in function["description"]
    assert "Wikipedia" not in function["description"]
    assert function["parameters"]["properties"]["sources"]["items"]["enum"] == ["nlab"]
    fetch = captured[1]
    assert "nLab" in fetch["description"]
    assert "Stacks Project" not in fetch["description"]
    assert "Wikipedia" not in fetch["description"]
    assert fetch["input_schema"]["properties"]["source"]["enum"] == ["nlab"]


async def test_same_agent_reloads_preferences_without_losing_checkpoint(
    session_factory,
) -> None:
    class CapturingModel(FakeMessagesListChatModel):
        bound_tool_names: list[tuple[str, ...]] = []

        def bind_tools(
            self,
            tools: Sequence[Any],
            *,
            tool_choice: str | None = None,
            **kwargs: Any,
        ) -> Runnable:
            del tool_choice, kwargs
            self.bound_tool_names.append(tuple(tool.name for tool in tools))
            return self

    await _set_enabled(session_factory, "nlab", "stacks", "wikipedia", "arxiv")
    model = CapturingModel(
        responses=[AIMessage(content="first"), AIMessage(content="second")]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    config = {"configurable": {"thread_id": "preference-toggle-thread"}}
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="first turn")]},
        config=config,
        context=context,
    )
    await _set_enabled(session_factory)
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="second turn")]},
        config=config,
        context=context,
    )

    assert "external_source_search" in model.bound_tool_names[-2]
    assert "arxiv_search" in model.bound_tool_names[-2]
    assert "external_source_search" not in model.bound_tool_names[-1]
    assert "arxiv_search" not in model.bound_tool_names[-1]
    assert [message.content for message in first["messages"][-2:]] == [
        "first turn",
        "first",
    ]
    assert [message.content for message in second["messages"][-4:]] == [
        "first turn",
        "first",
        "second turn",
        "second",
    ]


def _tool_call(name: str, **arguments: object) -> dict[str, object]:
    runtime = ToolRuntime(
        state={},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
        config={},
        stream_writer=lambda _: None,
        tool_call_id=f"call-{name}",
        store=None,
    )
    return {
        "name": name,
        "args": {**arguments, "runtime": runtime},
        "id": f"call-{name}",
        "type": "tool_call",
    }


class _ArxivSpy:
    called = False

    async def search(self, query):
        del query
        self.called = True
        return ()


async def test_execution_guard_rejects_stale_arxiv_call(session_factory) -> None:
    await _set_enabled(session_factory, "arxiv")
    service = _ArxivSpy()
    tools = _tools(session_factory, arxiv_research_service=service)
    arxiv_search = next(tool for tool in tools if tool.name == "arxiv_search")
    assert "arxiv_search" in {
        tool.name for tool in await _visible_tools(session_factory)
    }
    await _set_enabled(session_factory)

    result = await arxiv_search.ainvoke(
        _tool_call("arxiv_search", query="derived categories")
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "disabled" in result.content
    assert service.called is False


async def test_in_flight_arxiv_call_finishes_but_next_call_is_denied(
    session_factory,
) -> None:
    class BlockingArxivService:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self.calls = 0

        async def search(self, query):
            del query
            self.calls += 1
            self.entered.set()
            await self.release.wait()
            return ()

    await _set_enabled(session_factory, "arxiv")
    service = BlockingArxivService()
    arxiv_search = next(
        tool
        for tool in _tools(session_factory, arxiv_research_service=service)
        if tool.name == "arxiv_search"
    )
    running = asyncio.create_task(
        arxiv_search.ainvoke(_tool_call("arxiv_search", query="derived categories"))
    )
    await service.entered.wait()

    await _set_enabled(session_factory)
    service.release.set()
    completed = await running
    denied = await arxiv_search.ainvoke(
        _tool_call("arxiv_search", query="derived categories")
    )

    assert isinstance(completed, ToolMessage)
    assert completed.status == "success"
    assert isinstance(denied, ToolMessage)
    assert denied.status == "error"
    assert "disabled" in denied.content
    assert service.calls == 1


@pytest.mark.parametrize("source", ["nlab", "stacks", "wikipedia"])
async def test_execution_guards_reject_explicit_search_and_stale_fetch(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    async def forbidden_impl(**kwargs):
        del kwargs
        pytest.fail("A disabled external-source implementation was entered.")

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_search_impl",
        forbidden_impl,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_fetch_impl",
        forbidden_impl,
    )
    await _set_enabled(session_factory, source)
    assert "external_source_fetch" in {
        tool.name for tool in await _visible_tools(session_factory)
    }
    await _set_enabled(session_factory)
    tools = _tools(session_factory)
    search = next(tool for tool in tools if tool.name == "external_source_search")
    fetch = next(tool for tool in tools if tool.name == "external_source_fetch")

    search_result = await search.ainvoke(
        _tool_call("external_source_search", query="descent", sources=[source])
    )
    fetch_result = await fetch.ainvoke(
        _tool_call("external_source_fetch", source=source, article="article-key")
    )

    for result in (search_result, fetch_result):
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "disabled" in result.content


async def test_broad_search_passes_only_currently_enabled_sources(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_sources: tuple[str, ...] | None = None

    async def search_impl(**kwargs):
        nonlocal captured_sources
        captured_sources = kwargs["sources"]
        return {"sources": []}, {"entries": []}

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_search_impl", search_impl
    )
    await _set_enabled(session_factory, "stacks")
    search = next(
        tool
        for tool in _tools(session_factory)
        if tool.name == "external_source_search"
    )
    runtime = ToolRuntime(
        state={},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
        config={},
        stream_writer=lambda _: None,
        tool_call_id="call-broad-search",
        store=None,
    )

    result = await search.ainvoke(
        {
            "name": "external_source_search",
            "args": {"query": "descent", "runtime": runtime},
            "id": "call-broad-search",
            "type": "tool_call",
        }
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert captured_sources == ("stacks",)


@pytest.mark.parametrize(
    "error",
    (
        ExternalSourceHandleError("private supplied title"),
        ExternalSourceNotFoundError("private stale key"),
    ),
)
async def test_registered_fetch_contains_invalid_and_stale_references(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    async def failing_fetch(**kwargs):
        del kwargs
        raise error

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_fetch_impl",
        failing_fetch,
    )
    await _set_enabled(session_factory, "nlab")
    fetch = next(
        tool for tool in _tools(session_factory) if tool.name == "external_source_fetch"
    )

    result = await fetch.ainvoke(
        _tool_call(
            "external_source_fetch",
            source="nlab",
            article="fabricated page title / private key",
        )
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "external_source_search" in result.content
    assert "unchanged" in result.content
    assert "fabricated" not in result.content
    assert "private" not in result.content
    assert len(result.content) <= 200


async def test_registered_fetch_contains_temporary_unavailability(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_fetch(**kwargs):
        del kwargs
        raise ExternalSourceUnavailableError(
            "private SQL /tmp/corpus postgres://credential"
        )

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_fetch_impl",
        failing_fetch,
    )
    await _set_enabled(session_factory, "nlab")
    fetch = next(
        tool for tool in _tools(session_factory) if tool.name == "external_source_fetch"
    )

    result = await fetch.ainvoke(
        _tool_call(
            "external_source_fetch",
            source="nlab",
            article="pages/example.md",
        )
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "temporarily unavailable" in result.content
    assert "source-unavailable caveat" in result.content
    assert "postgres" not in result.content
    assert "/tmp" not in result.content
    assert len(result.content) <= 200


async def test_registered_fetch_contains_invalid_offset_validation(
    session_factory,
) -> None:
    await _set_enabled(session_factory, "nlab")
    fetch = next(
        tool for tool in _tools(session_factory) if tool.name == "external_source_fetch"
    )
    tool_call = _tool_call(
        "external_source_fetch",
        source="nlab",
        article="pages/example.md",
        offset=0,
    )

    result = await fetch.ainvoke(tool_call)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "line offset is invalid" in result.content
    assert "external_source_search" in result.content


async def test_registered_search_contains_invalid_input_validation(
    session_factory,
) -> None:
    await _set_enabled(session_factory, "nlab")
    search = next(
        tool
        for tool in _tools(session_factory)
        if tool.name == "external_source_search"
    )

    result = await search.ainvoke(
        _tool_call(
            "external_source_search",
            query="   ",
            sources=["nlab"],
        )
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "arguments are invalid" in result.content
    assert "external_source_search" in result.content
