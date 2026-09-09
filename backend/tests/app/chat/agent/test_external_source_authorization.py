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
from pydantic import ValidationError

import app.chat.agent.external_source_authorization as authorization_module
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.external_source_authorization import (
    ExternalSourceAuthorizationSnapshot,
    ExternalSourceToolAuthorizationMiddleware,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES
from app.core.config import get_settings
from app.external_sources.errors import (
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
    "search_project",
    "search_statements",
    "read_source",
    "search_external_sources",
    "search_arxiv",
}
CORE_TOOLS = {
    "list_project_documents",
    "search_project",
    "search_statements",
    "read_source",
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
            CORE_TOOLS | {"search_arxiv"},
            (),
            (),
            id="arxiv-only",
        ),
        pytest.param(
            ("nlab",),
            CORE_TOOLS | {"search_external_sources"},
            ("nLab",),
            ("Stacks Project", "Wikipedia"),
            id="nlab-only",
        ),
        pytest.param(
            ("stacks",),
            CORE_TOOLS | {"search_external_sources"},
            ("Stacks Project",),
            ("nLab", "Wikipedia"),
            id="stacks-only",
        ),
        pytest.param(
            ("wikipedia",),
            CORE_TOOLS | {"search_external_sources"},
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
        tool.description for tool in visible if tool.name in {"search_external_sources"}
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
async def test_model_tool_schemas_match_static_local_source_contract(
    session_factory,
    enabled: tuple[str, ...],
) -> None:
    await _set_enabled(session_factory, *enabled)

    visible = await _visible_tools(session_factory)
    for visible_tool in visible:
        parameters = convert_to_openai_tool(visible_tool)["function"]["parameters"]
        assert parameters["additionalProperties"] is False
    reader = next(tool for tool in visible if tool.name == "read_source")
    assert (
        convert_to_openai_tool(reader)["function"]["parameters"]
        == (
            convert_to_openai_tool(PDF_CHAT_TOOL_INPUT_TYPES["read_source"])[
                "function"
            ]["parameters"]
        )
    )
    local_tools = {
        tool.name: tool for tool in visible if tool.name in {"search_external_sources"}
    }

    if not enabled:
        assert local_tools == {}
        return

    assert set(local_tools) == {"search_external_sources"}
    search_parameters = convert_to_openai_tool(local_tools["search_external_sources"])[
        "function"
    ]["parameters"]
    expected_search_parameters = convert_to_openai_tool(
        PDF_CHAT_TOOL_INPUT_TYPES["search_external_sources"]
    )["function"]["parameters"]
    assert search_parameters == expected_search_parameters


async def test_provider_native_dict_tools_are_rejected_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def load_authorization(_session_factory):
        return ExternalSourceAuthorizationSnapshot(
            enabled_sources=frozenset({ExternalSourcePreferenceSource.NLAB})
        )

    monkeypatch.setattr(
        authorization_module,
        "load_external_source_authorization",
        load_authorization,
    )
    middleware = ExternalSourceToolAuthorizationMiddleware(
        session_factory=object(),  # type: ignore[arg-type]
    )
    request = ModelRequest(
        model=EchoChatModel(),
        messages=[],
        runtime=Runtime(context=None),
        tools=[{"name": "search_external_sources"}],
    )

    async def handle(_filtered: ModelRequest) -> ModelResponse:
        return ModelResponse(result=[AIMessage(content="ok")])

    with pytest.raises(TypeError, match="model tools must be BaseTool instances"):
        await middleware.awrap_model_call(request, handle)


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
    project_id = str(uuid4())

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="first turn")]},
        config=config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )
    await _set_enabled(session_factory)
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="second turn")]},
        config=config,
        context=_pdf_chat_model_call_context(project_id=project_id),
    )

    assert "search_external_sources" in model.bound_tool_names[-2]
    assert "search_arxiv" in model.bound_tool_names[-2]
    assert "search_external_sources" not in model.bound_tool_names[-1]
    assert "search_arxiv" not in model.bound_tool_names[-1]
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
    search_arxiv = next(tool for tool in tools if tool.name == "search_arxiv")
    assert "search_arxiv" in {
        tool.name for tool in await _visible_tools(session_factory)
    }
    await _set_enabled(session_factory)

    with pytest.raises(ModelToolUnavailableError, match="disabled"):
        await search_arxiv.ainvoke(
            _tool_call("search_arxiv", query="derived categories")
        )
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
    search_arxiv = next(
        tool
        for tool in _tools(session_factory, arxiv_research_service=service)
        if tool.name == "search_arxiv"
    )
    running = asyncio.create_task(
        search_arxiv.ainvoke(_tool_call("search_arxiv", query="derived categories"))
    )
    await service.entered.wait()

    await _set_enabled(session_factory)
    service.release.set()
    completed = await running
    with pytest.raises(ModelToolUnavailableError, match="disabled"):
        await search_arxiv.ainvoke(
            _tool_call("search_arxiv", query="derived categories")
        )

    assert isinstance(completed, ToolMessage)
    assert completed.status == "success"
    assert service.calls == 1


@pytest.mark.parametrize("source", ["nlab", "stacks", "wikipedia"])
async def test_execution_guards_reject_explicit_search_and_stale_read(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    async def forbidden_impl(**kwargs):
        del kwargs
        pytest.fail("A disabled external-source implementation was entered.")

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.search_external_sources_impl",
        forbidden_impl,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_read_impl",
        forbidden_impl,
    )
    await _set_enabled(session_factory, source)
    assert "read_source" in {
        tool.name for tool in await _visible_tools(session_factory)
    }
    await _set_enabled(session_factory)
    tools = _tools(session_factory)
    search = next(tool for tool in tools if tool.name == "search_external_sources")
    fetch = next(tool for tool in tools if tool.name == "read_source")

    with pytest.raises(ModelToolUnavailableError, match="disabled"):
        await search.ainvoke(
            _tool_call("search_external_sources", query="descent", sources=[source])
        )
    with pytest.raises(ModelToolUnavailableError, match="disabled"):
        await fetch.ainvoke(
            _tool_call("read_source", source=source, reference="homotopy")
        )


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
        "app.chat.agent.tool.registration.search_external_sources_impl", search_impl
    )
    await _set_enabled(session_factory, "stacks")
    search = next(
        tool
        for tool in _tools(session_factory)
        if tool.name == "search_external_sources"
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
            "name": "search_external_sources",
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
    (ExternalSourceNotFoundError("private stale key"),),
)
async def test_registered_read_contains_missing_reference_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    async def failing_fetch(**kwargs):
        del kwargs
        raise error

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_read_impl",
        failing_fetch,
    )
    await _set_enabled(session_factory, "nlab")
    fetch = next(tool for tool in _tools(session_factory) if tool.name == "read_source")

    with pytest.raises(ModelToolInputError) as exc_info:
        await fetch.ainvoke(
            _tool_call(
                "read_source",
                source="nlab",
                reference="homotopy",
            )
        )

    message = str(exc_info.value)
    assert "search_external_sources" in message
    assert "source/reference pair" in message
    assert "fabricated" not in message
    assert "private" not in message
    assert len(message) <= 200


async def test_registered_read_contains_temporary_unavailability(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_fetch(**kwargs):
        del kwargs
        raise ExternalSourceUnavailableError(
            "private SQL /tmp/corpus postgres://credential"
        )

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_read_impl",
        failing_fetch,
    )
    await _set_enabled(session_factory, "nlab")
    fetch = next(tool for tool in _tools(session_factory) if tool.name == "read_source")

    with pytest.raises(ModelToolUnavailableError) as exc_info:
        await fetch.ainvoke(
            _tool_call(
                "read_source",
                source="nlab",
                reference="homotopy",
            )
        )

    message = str(exc_info.value)
    assert "temporarily unavailable" in message
    assert "text is unavailable" in message
    assert "postgres" not in message
    assert "/tmp" not in message
    assert len(message) <= 200


@pytest.mark.parametrize(
    "arguments",
    [
        {"source": "nlab", "reference": ""},
        {"source": "nlab", "reference": "   "},
        {"source": "invalid", "reference": "homotopy"},
    ],
)
async def test_registered_reader_contains_invalid_argument_validation(
    session_factory, arguments
) -> None:
    await _set_enabled(session_factory, "nlab")
    reader = next(
        tool for tool in _tools(session_factory) if tool.name == "read_source"
    )
    with pytest.raises(ValidationError):
        await reader.ainvoke(_tool_call("read_source", **arguments))


async def test_execution_guard_rejects_stale_arxiv_read(
    session_factory, monkeypatch
) -> None:
    async def forbidden_read(**_kwargs):
        pytest.fail("Disabled arXiv read entered acquisition")

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.arxiv_read_impl", forbidden_read
    )
    await _set_enabled(session_factory, "arxiv")
    reader = next(
        tool
        for tool in _tools(session_factory, arxiv_research_service=object())
        if tool.name == "read_source"
    )
    await _set_enabled(session_factory)
    with pytest.raises(ModelToolUnavailableError, match="disabled"):
        # Deliberately non-resolving, valid-shape arXiv fixture.
        await reader.ainvoke(
            _tool_call("read_source", source="arxiv", reference="2012.40071")
        )
    assert "read_source" in {
        tool.name for tool in await _visible_tools(session_factory)
    }


async def test_registered_search_contains_invalid_input_validation(
    session_factory,
) -> None:
    await _set_enabled(session_factory, "nlab")
    search = next(
        tool
        for tool in _tools(session_factory)
        if tool.name == "search_external_sources"
    )

    with pytest.raises(ValidationError):
        await search.ainvoke(
            _tool_call(
                "search_external_sources",
                query="   ",
                sources=["nlab"],
            )
        )
