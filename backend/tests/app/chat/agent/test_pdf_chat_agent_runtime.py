from __future__ import annotations

import asyncio
import warnings
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
import app.statement_index.name_search as statement_name_search_module
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain.tools import tool
from langgraph.runtime import Runtime
from sqlalchemy import select

from app.arxiv.research import ArxivHtmlUnavailableError
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.chat_model import (
    OpenRouterChatLiteLLM,
    ProviderRetryChatLiteLLM,
)
from app.chat.agent.pdf_chat import (
    ContextPdfChatModelResolver,
    SelectPdfChatModelMiddleware,
    _model_call_correlation,
    create_pdf_chat_agent as create_production_pdf_chat_agent,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.agent.zai_chat_model import ZaiChatModel
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.db.types import PRODUCTION_EMBEDDING_DIMENSIONS
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.regions import AppLineRegion, AppPdfRegion
from app.llm_registry.task_routing import ResolvedLlmRoute
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.provenance import (
    model_execution_ref_from_message,
    model_execution_ref_from_route,
)
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from doc_processing.arxiv.research import ArxivRenderer
from doc_processing.llm_io.protocol_correction import (
    ProtocolMismatch,
    ProviderProtocolMismatchError,
)

from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    _seed_ready_document,
    compile_test_pdf_chat_agent,
    create_test_pdf_chat_agent as create_pdf_chat_agent,
)
from tests.app.chat_selection_helpers import admitted_chat_selection
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


async def _retrieve_seeded_agent_chunks(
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
        retrieval_result_from_persisted_chunk(chunk, score=2 / (60 + rank))
        for rank, chunk in enumerate(chunks[:limit], start=1)
    ]


def _assert_credential_not_rendered(value: object, credential: str) -> None:
    for rendered in (repr(value), str(value)):
        if credential in rendered:
            raise AssertionError("Credential appeared in an object representation.")


def test_pdf_chat_agent_config_uses_current_checkpoint_namespace() -> None:
    config = pdf_chat_agent_config(
        "thread-id",
        checkpoint_id="checkpoint-id",
        turn_id="turn-id",
        assistant_run_id="assistant-run-id",
    )

    assert config["configurable"] == {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:thread-id",
        "checkpoint_ns": "",
        "checkpoint_id": "checkpoint-id",
    }
    assert config["metadata"] == {
        CHAT_THREAD_ID_METADATA_KEY: "thread-id",
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        CHAT_TURN_ID_METADATA_KEY: "turn-id",
        CHAT_ASSISTANT_RUN_ID_METADATA_KEY: "assistant-run-id",
    }


@pytest.mark.parametrize("checkpoint_id", ("", "   ", 1, object()))
def test_pdf_chat_agent_config_rejects_invalid_checkpoint_id(
    checkpoint_id: object,
) -> None:
    with pytest.raises(ValueError, match="Checkpoint id must be a nonblank string"):
        pdf_chat_agent_config(
            "thread-id",
            checkpoint_id=checkpoint_id,  # type: ignore[arg-type]
        )


async def test_pdf_chat_model_call_context_is_required_at_langchain_boundary() -> None:
    agent = create_pdf_chat_agent(
        model=ScriptedToolChatModel(responses=[AIMessage(content="Unused.")]),
        checkpointer=create_memory_checkpointer(),
    )

    with pytest.raises(RuntimeError) as exc_info:
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Missing context")]},
            config={"configurable": {"thread_id": "missing-context"}},
            context=None,  # type: ignore[arg-type]
        )
    assert str(exc_info.value) == "PDF chat model-call context is required."


@pytest.mark.parametrize("model_kind", ("litellm", "openrouter", "zai"))
async def test_run_model_is_representation_safe_through_langgraph_request(
    monkeypatch: pytest.MonkeyPatch,
    model_kind: str,
) -> None:
    credential = f"runtime-{model_kind}-model-request-credential-sentinel"
    if model_kind == "zai":
        model = ZaiChatModel(
            model="glm-repr-safe",
            api_key=credential,
            base_url="https://api.z.ai/api/paas/v4/",
            request_timeout=10,
        )
    else:
        model_type = (
            OpenRouterChatLiteLLM
            if model_kind == "openrouter"
            else ProviderRetryChatLiteLLM
        )
        model = model_type(
            model=f"{model_kind}/repr-safe",
            api_key=credential,
            api_base=f"https://{model_kind}.example.test/v1",
            custom_llm_provider=model_kind,
        )
        model.client = SimpleNamespace()
        model._create_message_dicts([HumanMessage(content="test")], stop=None)
    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model",
        lambda **_kwargs: model,
    )
    agent = create_production_pdf_chat_agent(
        checkpointer=create_memory_checkpointer(),
        session_factory=get_session_factory(),
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )
    provider_slug = {
        "litellm": "openai",
        "openrouter": "openrouter",
        "zai": "zai",
    }[model_kind]
    admitted_context = _pdf_chat_model_call_context(
        project_id=str(uuid4()),
        agent_model=f"{model_kind}-representation-safe",
        agent_provider=provider_slug,
        agent_base_url=f"https://{model_kind}.example.test/v1",
    )
    install_run_model = getattr(agent, "_context_with_run_model")

    run_context = install_run_model(admitted_context)
    runtime = Runtime(context=run_context)
    request = ModelRequest(
        model=ScriptedToolChatModel(responses=[AIMessage(content="unused")]),
        messages=[],
        runtime=runtime,
    )
    middleware = SelectPdfChatModelMiddleware()
    handled_request: ModelRequest | None = None

    async def handle(selected_request: ModelRequest) -> ModelResponse:
        nonlocal handled_request
        handled_request = selected_request
        return ModelResponse(result=[AIMessage(content="handled")])

    response = await middleware.awrap_model_call(request, handle)

    if run_context["runModel"] is not model:
        raise AssertionError("Run context retained the wrong model.")
    assert handled_request is not None
    if handled_request.model is not model:
        raise AssertionError("Model middleware received the wrong model.")
    assert response.result[0].content == "handled"
    for value in (model, run_context, runtime, handled_request):
        _assert_credential_not_rendered(value, credential)


async def test_protocol_correction_is_retained_for_later_run_model_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.chat.runs.agent_runtime import AgentRuntimeOverride

    route = ResolvedLlmRoute(
        provider_slug="openai",
        adapter_family="openai_compatible",
        remote_model_id="test-model",
        base_url="https://provider.example/v1",
        api_key_secret=ApiKeySecret("secret-key"),
        api_protocol="chat_completions",
    )
    initial_model = ScriptedToolChatModel(responses=[])
    corrected_model = ScriptedToolChatModel(responses=[])
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=route,
        execution_ref=model_execution_ref_from_route(route),
    )
    context["runModel"] = initial_model
    context["runModelExecutionRef"] = model_execution_ref_from_route(route)
    request = ModelRequest(
        model=initial_model,
        messages=[HumanMessage(content="question")],
        runtime=Runtime(context=context),
    )
    selected_protocols: list[str] = []

    def create_corrected_model(*, route: ResolvedLlmRoute, **_kwargs: Any):
        selected_protocols.append(route.api_protocol)
        return corrected_model

    calls = 0

    async def handle(selected_request: ModelRequest) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            provider_error = RuntimeError("provider-body-secret")
            raise ProviderProtocolMismatchError(
                ProtocolMismatch("chat_completions", "responses"),
                provider_error=provider_error,
            )
        assert selected_request.model is corrected_model
        return ModelResponse(result=[AIMessage(content="corrected answer")])

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model",
        create_corrected_model,
    )
    middleware = SelectPdfChatModelMiddleware(
        settings=get_settings(),
    )
    response = await middleware.awrap_model_call(request, handle)
    later_response = await middleware.awrap_model_call(request, handle)

    async def reject_later_round(_selected_request: ModelRequest) -> ModelResponse:
        raise ProviderProtocolMismatchError(
            ProtocolMismatch("responses", "chat_completions"),
            provider_error=RuntimeError("later corrected round mismatch"),
        )

    with pytest.raises(RuntimeError, match="later corrected round mismatch"):
        await middleware.awrap_model_call(request, reject_later_round)

    assert calls == 3
    assert selected_protocols == ["responses"]
    assert context["runModel"] is corrected_model
    assert context["runModelExecutionRef"].api_protocol == "responses"
    assert model_execution_ref_from_message(response.result[0]).api_protocol == (
        "responses"
    )
    assert model_execution_ref_from_message(later_response.result[0]).api_protocol == (
        "responses"
    )


@pytest.mark.parametrize(
    ("context_key", "field_label"),
    (
        ("correlationRequestId", "request id"),
        ("correlationThreadId", "thread_id"),
        ("correlationChatMessageId", "chat_message_id"),
        ("correlationChatTurnId", "chat_turn_id"),
    ),
)
def test_pdf_chat_model_call_correlation_rejects_missing_correlation_key(
    context_key: str,
    field_label: str,
) -> None:
    context: Any = _pdf_chat_model_call_context(project_id=str(uuid4()))
    del context[context_key]

    with pytest.raises(RuntimeError, match=field_label):
        _model_call_correlation(context)


@pytest.mark.parametrize(
    ("context_key", "field_label"),
    (
        ("correlationRequestId", "request id"),
        ("correlationThreadId", "thread_id"),
        ("correlationChatMessageId", "chat_message_id"),
        ("correlationChatTurnId", "chat_turn_id"),
    ),
)
def test_pdf_chat_model_call_correlation_rejects_none_correlation_values(
    context_key: str,
    field_label: str,
) -> None:
    context: Any = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context[context_key] = None

    with pytest.raises(RuntimeError, match=field_label):
        _model_call_correlation(context)


@pytest.mark.parametrize(
    ("context_key", "field_name", "value"),
    (
        pytest.param("project_id", "project_id", "", id="project-id-empty"),
        pytest.param(
            "correlationThreadId",
            "thread_id",
            "",
            id="thread-id-empty",
        ),
        pytest.param(
            "correlationChatMessageId",
            "chat_message_id",
            "",
            id="message-id-empty",
        ),
        pytest.param(
            "correlationChatTurnId",
            "chat_turn_id",
            "",
            id="turn-id-empty",
        ),
        pytest.param(
            "correlationThreadId",
            "thread_id",
            "   ",
            id="uuid-whitespace",
        ),
    ),
)
def test_pdf_chat_model_call_correlation_rejects_blank_required_fields(
    context_key: str,
    field_name: str,
    value: str,
) -> None:
    context: Any = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context[context_key] = value

    with pytest.raises(ValueError, match=field_name):
        _model_call_correlation(context)


def test_pdf_chat_model_call_correlation_rejects_blank_request_id() -> None:
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["correlationRequestId"] = ""

    with pytest.raises(RuntimeError, match="request id"):
        _model_call_correlation(context)


def test_pdf_chat_model_call_correlation_uses_routed_correlation_context() -> None:
    project_id = uuid4()
    thread_id = uuid4()
    message_id = uuid4()
    turn_id = uuid4()
    context = _pdf_chat_model_call_context(
        project_id=str(project_id),
        correlation_request_id="req_pdf_chat_routed",
        correlation_thread_id=str(thread_id),
        correlation_chat_message_id=str(message_id),
        correlation_chat_turn_id=str(turn_id),
    )

    correlation = _model_call_correlation(context)

    assert correlation.request_id == "req_pdf_chat_routed"
    assert correlation.project_id == project_id
    assert correlation.thread_id == thread_id
    assert correlation.chat_message_id == message_id
    assert correlation.chat_turn_id == turn_id


async def test_pdf_chat_agent_preserves_system_messages_before_model_call(
    session_factory,
) -> None:
    captured_messages: list[Any] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_messages.extend(messages)
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(responses=[AIMessage(content="Done.")]),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(content="<reading_position>Page 3</reading_position>"),
                SystemMessage(
                    content="<active_selections>Theorem text</active_selections>"
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config={"configurable": {"thread_id": "flatten-system-thread"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    system_messages = [
        message for message in captured_messages if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "You are an expert assistant" not in str(system_messages[0].content)
    assert "<reading_position>Page 3</reading_position>" in str(
        system_messages[0].content
    )
    assert "<active_selections>Theorem text</active_selections>" in str(
        system_messages[1].content
    )
    assert [type(message) for message in captured_messages] == [
        SystemMessage,
        SystemMessage,
        HumanMessage,
    ]


async def test_pdf_chat_agent_astream_uses_explicit_model_call_context(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
) -> None:
    def unexpected_provider_model(**_kwargs: object) -> None:
        raise AssertionError("Explicit models must bypass provider construction.")

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model",
        unexpected_provider_model,
    )
    agent = create_pdf_chat_agent(
        model=ScriptedToolChatModel(responses=[AIMessage(content="Streamed.")]),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    chunks = [
        chunk
        async for chunk in agent.astream(
            {"messages": [HumanMessage(content="Stream with context")]},
            config={"configurable": {"thread_id": "explicit-stream-context"}},
            context=_pdf_chat_model_call_context(project_id=str(uuid4())),
            stream_mode=["updates", "messages"],
            version="v2",
        )
    ]

    assert chunks


async def test_pdf_chat_agent_keeps_initial_and_later_system_messages_separate(
    session_factory,
) -> None:
    captured_calls: list[list[Any]] = []

    class CapturingChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            captured_calls.append(list(messages))
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    agent = create_pdf_chat_agent(
        model=CapturingChatModel(
            responses=[
                AIMessage(content="First answer."),
                AIMessage(content="Second answer."),
            ]
        ),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    config = {"configurable": {"thread_id": "preserve-system-thread"}}

    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content=(
                        "Base prompt\n\n<active_selections>Initial</active_selections>"
                    )
                ),
                HumanMessage(content="Explain this"),
            ]
        },
        config=config,
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )
    await agent.ainvoke(
        {
            "messages": [
                SystemMessage(
                    content="<reading_position>Later page</reading_position>"
                ),
                HumanMessage(content="Continue"),
            ]
        },
        config=config,
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    assert len(captured_calls) == 2
    second_call = captured_calls[1]
    system_messages = [
        message for message in second_call if isinstance(message, SystemMessage)
    ]
    assert len(system_messages) == 2
    assert "<active_selections>Initial</active_selections>" in str(
        system_messages[0].content
    )
    assert "<reading_position>Later page</reading_position>" in str(
        system_messages[1].content
    )
    assert "<reading_position>Later page</reading_position>" not in str(
        system_messages[0].content
    )


async def test_agent_uses_retrieval_tool_for_one_turn(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_agent_chunks)
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_model_call_context(project_id=project["id"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content="Find the theorem statement")]},
            config=config,
            context=context,
        )

    assert isinstance(result["messages"][-1], AIMessage)
    assert "retrieved chunk" in result["messages"][-1].content.lower()
    assert any(isinstance(message, ToolMessage) for message in result["messages"])
    assert not [
        warning
        for warning in caught
        if "PydanticSerializationUnexpectedValue" in str(warning.message)
    ]


async def test_agent_allows_tool_from_custom_middleware(session_factory) -> None:
    @tool
    def custom_lookup(query: str) -> str:
        """Look up custom middleware data."""
        return f"custom lookup result for {query}"

    class CustomToolMiddleware(AgentMiddleware):
        tools = [custom_lookup]

    class ObservingToolChatModel(ScriptedToolChatModel):
        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kwargs,
        ):
            if self.i == 1:
                assert any(
                    isinstance(message, ToolMessage)
                    and "custom lookup result for theorem" in str(message.content)
                    for message in messages
                )
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )

    fake_model = ObservingToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "custom_lookup",
                        "args": {"query": "theorem"},
                        "id": "call-custom",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Observed custom lookup result."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
        middleware=[CustomToolMiddleware()],
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the custom lookup")]},
        config={"configurable": {"thread_id": "custom-tool-thread"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert result["messages"][-1].content == "Observed custom lookup result."
    assert any(
        "custom lookup result for theorem" in str(message.content)
        for message in tool_messages
    )
    assert not any(message.name == "invalid_tool" for message in tool_messages)


async def test_agent_hides_invalid_tool_from_model_bound_tools(session_factory) -> None:
    @tool
    def custom_lookup(query: str) -> str:
        """Look up custom middleware data."""
        return f"custom lookup result for {query}"

    class CustomToolMiddleware(AgentMiddleware):
        tools = [custom_lookup]

    bound_tool_names: set[str] = set()

    class RecordingToolChatModel(ScriptedToolChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
            del tool_choice, kwargs
            for tool_like in tools:
                assert isinstance(tool_like, BaseTool)
                bound_tool_names.add(tool_like.name)
            return self

    agent = create_pdf_chat_agent(
        model=RecordingToolChatModel(responses=[AIMessage(content="Done.")]),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
        middleware=[CustomToolMiddleware()],
    )

    await agent.ainvoke(
        {"messages": [HumanMessage(content="Answer without tools")]},
        config={"configurable": {"thread_id": "hidden-invalid-tool-thread"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    assert "invalid_tool" not in bound_tool_names
    assert {
        "list_project_documents",
        "retrieve_project_context",
        "statement_search",
        "read_file",
        "custom_lookup",
    } <= bound_tool_names


async def test_agent_list_project_documents_uses_runtime_project_scope(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Captured project document"
    )
    _, external_document_id = await app_factory.create_project_with_document(
        title="External project document"
    )
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_project_documents",
                        "args": {},
                        "id": "call-list-project-documents",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The captured project document is available."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="List the project documents")]},
        config={"configurable": {"thread_id": "thread-list-project-documents"}},
        context=_pdf_chat_model_call_context(project_id=str(project_id)),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].name == "list_project_documents"
    assert str(document_id) in tool_messages[0].content
    assert "Captured project document" in tool_messages[0].content
    assert str(external_document_id) not in tool_messages[0].content
    assert result["messages"][-1].content == (
        "The captured project document is available."
    )


async def test_agent_statement_search_defaults_to_runtime_project_current_pdf(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    async def resolve_search_geometry(_document_id, spans, *, session):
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
        statement_name_search_module,
        "resolve_geometry_for_markdown_spans",
        resolve_search_geometry,
    )
    project_id = await app_factory.create_project(name="Captured statements")
    document_id = await app_factory.create_statement_ready_document(
        title="Captured statement document",
        ocr_markdown="Theorem 1.1. Captured project result.",
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1.1",
                    "system_number": "1",
                    "statement": "Theorem 1.1. Captured project result.",
                }
            ]
        },
    )
    await app_factory.link_document(project_id, document_id)
    external_project_id = await app_factory.create_project(name="External statements")
    external_document_id = await app_factory.create_statement_ready_document(
        title="External statement document",
        ocr_markdown="Theorem 1.1. External project result.",
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1.1",
                    "system_number": "1",
                    "statement": "Theorem 1.1. External project result.",
                }
            ]
        },
    )
    await app_factory.link_document(external_project_id, external_document_id)
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "statement_search",
                        "args": {"query": "Theorem 1.1"},
                        "id": "call-statement-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The captured theorem was found."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find Theorem 1.1")]},
        config={"configurable": {"thread_id": "thread-statement-current"}},
        context=_pdf_chat_model_call_context(
            project_id=str(project_id),
            current_pdf=CurrentPdfContext(document_id=str(document_id)),
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 1
    statement_message = tool_messages[0]
    assert statement_message.name == "statement_search"
    assert "Captured project result" in statement_message.content
    assert statement_message.artifact is not None
    assert str(external_document_id) not in statement_message.content
    assert "External project result" not in statement_message.content
    assert result["messages"][-1].content == "The captured theorem was found."


async def test_agent_statement_search_rejects_document_from_other_project(
    app_factory,
    session_factory,
) -> None:
    project_id = await app_factory.create_project(name="Captured statements")
    document_id = await app_factory.create_statement_ready_document(
        title="Captured statement document",
        ocr_markdown="Theorem 1.1. Captured project result.",
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1.1",
                    "system_number": "1",
                    "statement": "Theorem 1.1. Captured project result.",
                }
            ]
        },
    )
    await app_factory.link_document(project_id, document_id)
    external_project_id = await app_factory.create_project(name="External statements")
    external_document_id = await app_factory.create_statement_ready_document(
        title="External statement document",
        ocr_markdown="Theorem 9.9. External project secret.",
        resolved_statements={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "9.9",
                    "system_number": "1",
                    "statement": "Theorem 9.9. External project secret.",
                }
            ]
        },
    )
    await app_factory.link_document(external_project_id, external_document_id)
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "statement_search",
                        "args": {
                            "query": "Theorem 9.9",
                            "document_id": str(external_document_id),
                        },
                        "id": "call-statement-external",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The external theorem should not be visible."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    with pytest.raises(ValueError) as exc_info:
        await agent.ainvoke(
            {"messages": [HumanMessage(content="Find Theorem 9.9")]},
            config={"configurable": {"thread_id": "thread-statement-external"}},
            context=_pdf_chat_model_call_context(
                project_id=str(project_id),
                current_pdf=CurrentPdfContext(document_id=str(document_id)),
            ),
        )
    assert str(exc_info.value) == (
        "Requested document is not linked to the configured project."
    )
    assert "External project secret" not in str(exc_info.value)


async def test_agent_retrieval_scope_current_pdf_uses_runtime_context(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_agent_chunks)
    project_id, current_document_id = await app_factory.create_project_with_document(
        title="current"
    )
    other_document_id = await app_factory.add_project_document(
        project_id, title="other", with_ocr=False
    )
    project = {"id": str(project_id)}
    current_document = {"id": str(current_document_id)}
    other_document = {"id": str(other_document_id)}

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=UUID(current_document["id"]),
                    chunk_id="current-chunk",
                    text="Current PDF retrieval context.",
                    search_text="current pdf retrieval context",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[],
                    embedding=[0.5] + [0.0] * (PRODUCTION_EMBEDDING_DIMENSIONS - 1),
                ),
                DocumentChunk(
                    document_id=UUID(other_document["id"]),
                    chunk_id="other-chunk",
                    text="Other PDF retrieval context.",
                    search_text="other pdf retrieval context",
                    markdown_start_offset=0,
                    markdown_end_offset=1,
                    statement_part_memberships_json=[],
                    embedding=[2.0] + [0.0] * (PRODUCTION_EMBEDDING_DIMENSIONS - 1),
                ),
            ]
        )
        await session.commit()

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {
                            "query": "retrieval context",
                            "scope": "current_pdf",
                            "limit": 2,
                        },
                        "id": "call-retrieve-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF context was retrieved."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Search the open PDF")]},
        config={"configurable": {"thread_id": "thread-current-retrieval"}},
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            current_pdf=CurrentPdfContext(document_id=current_document["id"]),
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "Current PDF retrieval context." in tool_messages[-1].content
    assert "Other PDF retrieval context." not in tool_messages[-1].content


async def test_agent_can_read_file_before_answering(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    await _seed_ready_document(
        session_factory, document["id"], markdown="Alpha\nBeta\nGamma"
    )

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 2,
                            "limit": 1,
                        },
                        "id": "call-read-markdown",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The requested markdown line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2")]},
        config={"configurable": {"thread_id": "thread-read-markdown"}},
        context=_pdf_chat_model_call_context(project_id=project["id"]),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content
    assert "beta" in result["messages"][-1].content.lower()


async def test_agent_read_file_defaults_to_current_pdf_document(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    await _seed_ready_document(session_factory, document["id"], markdown="Alpha\nBeta")

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"offset": 2, "limit": 1},
                        "id": "call-read-current",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The current PDF line says Beta."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Read line 2 of the open PDF")]},
        config={"configurable": {"thread_id": "thread-read-current"}},
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            current_pdf=CurrentPdfContext(document_id=document["id"]),
        ),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    assert "00002 | Beta" in tool_messages[-1].content


async def test_agent_can_make_multiple_tool_calls_before_answering(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_agent_chunks)
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {
                            "document_id": document["id"],
                            "offset": 1,
                            "limit": 2,
                        },
                        "id": "call-read-file",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is confirmed by retrieval and OCR lines."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    context = _pdf_chat_model_call_context(project_id=project["id"])

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find and confirm the theorem statement")]},
        config={"configurable": {"thread_id": "thread-multi-tool"}},
        context=context,
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 2
    assert [(message.name, message.tool_call_id) for message in tool_messages] == [
        ("retrieve_project_context", "call-retrieve"),
        ("read_file", "call-read-file"),
    ]

    assert "This theorem statement is stored for retrieval." in (
        tool_messages[0].content
    )
    assert "This theorem statement is stored for retrieval." in (
        tool_messages[1].content
    )
    assert isinstance(result["messages"][-1], AIMessage)
    assert (
        result["messages"][-1].content
        == "The theorem statement is confirmed by retrieval and OCR lines."
    )


async def test_agent_continues_to_local_reference_after_arxiv_failure(
    session_factory,
    monkeypatch,
) -> None:
    secret_diagnostic = "secret renderer URL and upstream body"

    class FailingArxivService:
        async def read(self, *args, **kwargs):
            del args, kwargs
            raise ArxivHtmlUnavailableError(
                ((ArxivRenderer.official, secret_diagnostic),)
            )

    async def local_external_source_search(**kwargs):
        assert kwargs["sources"] == ("stacks",)
        return (
            {
                "sources": [
                    {
                        "source": "stacks",
                        "status": "success",
                        "results": [
                            {
                                "reference": {
                                    "source": "stacks",
                                    "article": "local-fallback.tex",
                                    "offset": 1,
                                },
                                "title": "Local fallback",
                                "chunk": "Local reference evidence.",
                            }
                        ],
                    }
                ]
            },
            {"entries": []},
        )

    arxiv_service = FailingArxivService()

    def build_tools_with_failing_arxiv(**kwargs):
        return build_pdf_chat_tools(
            **kwargs,
            arxiv_research_service=arxiv_service,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(
        "tests.app.chat_agent_helpers.build_pdf_chat_tools",
        build_tools_with_failing_arxiv,
    )
    monkeypatch.setattr(
        "app.chat.agent.tool.registration.external_source_search_impl",
        local_external_source_search,
    )
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "arxiv_read",
                        "args": {"versioned_arxiv_id": "2012.40076v2"},
                        "id": "call-arxiv-failure",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "external_source_search",
                        "args": {
                            "query": "derived categories",
                            "sources": ["stacks"],
                            "limit_per_source": 1,
                        },
                        "id": "call-local-reference",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="I used the local reference fallback."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Research derived categories")]},
        config={"configurable": {"thread_id": "thread-arxiv-fallback"}},
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )

    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert [(message.name, message.status) for message in tool_messages] == [
        ("arxiv_read", "error"),
        ("external_source_search", "success"),
    ]
    assert "HTML is unavailable" in tool_messages[0].content
    assert secret_diagnostic not in tool_messages[0].content
    assert "Local reference evidence." in tool_messages[1].content
    assert result["messages"][-1].content == "I used the local reference fallback."


async def test_agent_uses_selection_prompt_context_and_persists_messages(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(RetrievalService, "retrieve", _retrieve_seeded_agent_chunks)
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper"
    )
    project = {"id": str(project_id)}
    document = {"id": str(document_id)}
    await _seed_ready_document(session_factory, document["id"])

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "limit": 3},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="The theorem statement is stored in the retrieved chunk."
            ),
            AIMessage(
                content="The selected snippet resolves to the OCR block containing Selected text."
            ),
        ]
    )
    agent = create_pdf_chat_agent(
        model=fake_model,
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
    )
    config = {
        "configurable": {
            "thread_id": "thread-1",
        }
    }
    context = _pdf_chat_model_call_context(project_id=project["id"])

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Find the theorem statement")]},
        config=config,
        context=context,
    )
    assert "theorem statement" in first["messages"][-1].content.lower()

    selection = admitted_chat_selection(
        {
            "document_id": document["id"],
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 50, "y1": 10}],
                }
            ],
            "text": "Selected text",
        }
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the selected snippet")]},
        config=config,
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            selections=[selection],
        ),
    )

    assert "selected text" in second["messages"][-1].content.lower()
    all_messages = second["messages"]
    assert any(isinstance(message, ToolMessage) for message in all_messages)
    assert len(all_messages) >= 6


async def test_pdf_chat_agent_can_switch_models_per_turn_with_context(
    monkeypatch,
    session_factory,
) -> None:
    first_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by first model.")]
    )
    second_model = ScriptedToolChatModel(
        responses=[AIMessage(content="Answered by second model.")]
    )

    def create_model_from_route(*, route: ResolvedLlmRoute, **kwargs):
        del kwargs
        return first_model if route.remote_model_id == "first" else second_model

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model", create_model_from_route
    )
    agent = create_production_pdf_chat_agent(
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
        settings=get_settings(),
        embedding_runtime=StubEmbeddingRuntime(),
    )
    config = {"configurable": {"thread_id": "thread-model-switch"}}

    first = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model one")]},
        config=config,
        context=_pdf_chat_model_call_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="first",
            agent_provider="openai",
            agent_base_url="https://api.openai.com/v1",
        ),
    )
    second = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use model two")]},
        config=config,
        context=_pdf_chat_model_call_context(
            project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
            agent_model="second",
            agent_provider="openai",
            agent_base_url="https://api.openai.com/v1",
        ),
    )

    assert "first model" in first["messages"][-1].content
    assert "second model" in second["messages"][-1].content
    assert any(
        isinstance(message, AIMessage) and "first model" in message.content
        for message in second["messages"]
    )


async def test_pdf_chat_agent_constructs_one_model_for_multiple_rounds(
    monkeypatch,
    session_factory,
) -> None:
    model_ids: list[int] = []

    @tool
    def custom_lookup(query: str) -> str:
        """Look up deterministic test data."""
        return f"Found {query}"

    class CustomToolMiddleware(AgentMiddleware):
        tools = [custom_lookup]

        async def awrap_model_call(self, request, handler):
            model_ids.append(id(request.model))
            return await handler(request)

    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "custom_lookup",
                        "args": {"query": "theorem"},
                        "id": "call-custom-once",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Used the tool result."),
        ]
    )
    factory_routes: list[ResolvedLlmRoute] = []

    def create_model_from_route(*, route: ResolvedLlmRoute, **kwargs):
        del kwargs
        factory_routes.append(route)
        return model

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model", create_model_from_route
    )
    agent = compile_test_pdf_chat_agent(
        model_resolver=ContextPdfChatModelResolver(get_settings()),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
        middleware=[CustomToolMiddleware()],
    )

    admitted_context = _pdf_chat_model_call_context(
        project_id=str(uuid4()),
        agent_model="one-model-multiple-rounds",
        agent_provider="openai",
        agent_base_url="https://api.openai.com/v1",
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Use the lookup tool")]},
        config={"configurable": {"thread_id": "one-model-multiple-rounds"}},
        context=admitted_context,
    )

    assert result["messages"][-1].content == "Used the tool result."
    assert factory_routes == [admitted_context["agentRuntimeOverride"].resolved_route]
    assert "runModel" not in admitted_context
    assert model_ids == [id(model), id(model)]


async def test_pdf_chat_agent_constructs_isolated_models_for_concurrent_runs(
    monkeypatch,
    session_factory,
) -> None:
    credentials = {
        "first": "first-concurrent-run-credential-sentinel",
        "second": "second-concurrent-run-credential-sentinel",
    }
    created_routes: list[str] = []
    created_models: list[ZaiChatModel] = []
    captured_requests: list[ModelRequest] = []

    class CaptureModelRequestMiddleware(AgentMiddleware):
        async def awrap_model_call(self, request, handler):
            captured_requests.append(request)
            return await handler(request)

    def deterministic_generate(
        self,
        messages,
        stop=None,
        run_manager=None,
        **kwargs,
    ):
        del messages, stop, run_manager, kwargs
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=f"Answered by {self.model}."))
            ]
        )

    monkeypatch.setattr(ZaiChatModel, "_generate", deterministic_generate)

    def create_model_from_route(*, route: ResolvedLlmRoute, **kwargs):
        del kwargs
        created_routes.append(route.remote_model_id)
        model = ZaiChatModel(
            model=route.remote_model_id,
            api_key=route.api_key,
            base_url=route.base_url,
            request_timeout=10,
        )
        created_models.append(model)
        return model

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model", create_model_from_route
    )
    agent = compile_test_pdf_chat_agent(
        model_resolver=ContextPdfChatModelResolver(get_settings()),
        checkpointer=create_memory_checkpointer(),
        session_factory=session_factory,
        middleware=[CaptureModelRequestMiddleware()],
    )

    async def invoke(route: str):
        config = {"configurable": {"thread_id": f"concurrent-{route}"}}
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=f"Use {route}")]},
            config=config,
            context=_pdf_chat_model_call_context(
                project_id=str(uuid4()),
                agent_model=route,
                agent_api_key=credentials[route],
                agent_provider="zai",
                agent_base_url="https://api.z.ai/api/paas/v4/",
            ),
        )
        return result, await agent.aget_state(config)

    (first, first_checkpoint), (second, second_checkpoint) = await asyncio.gather(
        invoke("first"), invoke("second")
    )

    assert first["messages"][-1].content == "Answered by first."
    assert second["messages"][-1].content == "Answered by second."
    assert sorted(created_routes) == ["first", "second"]
    assert len(created_models) == 2
    assert len({id(model) for model in created_models}) == 2
    retained_credentials = {model.model: model.api_key for model in created_models}
    if retained_credentials != credentials:
        raise AssertionError("Concurrent runs retained incorrect credentials.")
    assert len(captured_requests) == 2
    for credential in credentials.values():
        for value in (
            *created_models,
            *captured_requests,
            first_checkpoint,
            second_checkpoint,
        ):
            _assert_credential_not_rendered(value, credential)
