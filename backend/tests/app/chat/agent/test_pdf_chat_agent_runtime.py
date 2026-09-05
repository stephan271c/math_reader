from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
import logging
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain.tools import tool
from langgraph.checkpoint.base import CheckpointTuple
from langgraph.runtime import Runtime
from litellm.exceptions import Timeout
from sqlalchemy import select

from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_ancestry import iter_checkpoint_ancestry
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
from app.chat.agent.provider_retry import (
    PROVIDER_RETRY_COUNT_METADATA_KEY,
    ProviderRetryKind,
    astream_provider_call,
)
import app.chat.agent.provider_retry as provider_retry_module
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_CHECKPOINT_KIND_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
    pdf_chat_agent_config,
    pdf_chat_turn_input_config,
)
from app.chat.agent.zai_chat_model import ZaiChatModel
from app.chat.checkpoints import CanonicalCheckpointError
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import human_message_parts, message_parts_to_storage
from app.chat.models import ChatMessage
from app.chat.observability import CHAT_PROVIDER_RETRY_EVENT_TYPE
from app.core.config import get_settings
from app.db.session import get_session_factory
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
from tests.app.observability.recording import diagnostic_events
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


def test_pdf_chat_turn_input_config_marks_the_human_owned_boundary() -> None:
    config = pdf_chat_turn_input_config(
        "thread-id",
        checkpoint_id="parent-checkpoint-id",
        turn_id="turn-id",
        human_message_id="human-message-id",
    )

    assert config["configurable"] == {
        "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:thread-id",
        "checkpoint_ns": "",
        "checkpoint_id": "parent-checkpoint-id",
    }
    assert config["metadata"] == {
        CHAT_THREAD_ID_METADATA_KEY: "thread-id",
        PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        CHAT_TURN_ID_METADATA_KEY: "turn-id",
        CHAT_CHECKPOINT_KIND_METADATA_KEY: PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
        CHAT_HUMAN_MESSAGE_ID_METADATA_KEY: "human-message-id",
    }


@pytest.mark.parametrize(
    "base_checkpoint_id", [None, PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID]
)
async def test_seeded_turn_input_checkpoint_can_start_sibling_attempts(
    monkeypatch: pytest.MonkeyPatch,
    base_checkpoint_id: str | None,
) -> None:
    async def allow_registered_tools(tools, **_kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        allow_registered_tools,
    )
    checkpointer = create_memory_checkpointer()
    agent = create_pdf_chat_agent(
        model=ScriptedToolChatModel(
            responses=[AIMessage(content="first"), AIMessage(content="second")]
        ),
        checkpointer=checkpointer,
    )
    thread_id = uuid4()
    turn_id = uuid4()
    human_message_id = uuid4()
    input_config = await agent.aseed_turn_input(
        {"messages": [HumanMessage(content="question", id=str(human_message_id))]},
        pdf_chat_turn_input_config(
            str(thread_id),
            checkpoint_id=base_checkpoint_id,
            turn_id=str(turn_id),
            human_message_id=str(human_message_id),
        ),
    )
    input_checkpoint_id = input_config["configurable"]["checkpoint_id"]

    snapshot = await agent.aget_state(input_config)
    assert snapshot.next
    assert [message.content for message in snapshot.values["messages"]] == ["question"]
    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        parts_json=message_parts_to_storage(
            human_message_parts(message_id=human_message_id, text="question")
        ),
        search_text="question",
        canonical_index=0,
        metadata_json=None,
        input_checkpoint_id=input_checkpoint_id,
        turn_id=turn_id,
    )
    replay = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).replay_turn_input_checkpoint(
        thread_id=thread_id,
        human_message=human_message,
        expected_base=None,
        allow_clean_root=True,
    )
    assert [message.content for message in replay.messages] == ["question"]

    outputs = []
    assistant_run_ids = []
    for expected in ("first", "second"):
        assistant_run_id = uuid4()
        assistant_run_ids.append(assistant_run_id)
        output = await agent.ainvoke(
            None,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=input_checkpoint_id,
                turn_id=str(turn_id),
                assistant_run_id=str(assistant_run_id),
            ),
            context=_pdf_chat_model_call_context(
                project_id=str(uuid4()),
                correlation_thread_id=str(thread_id),
                correlation_chat_message_id=str(assistant_run_id),
                correlation_chat_turn_id=str(turn_id),
            ),
        )
        assert output["messages"][-1].content == expected
        outputs.append(output)

    checkpoints = [
        checkpoint
        async for checkpoint in checkpointer.alist(
            pdf_chat_agent_config(str(thread_id))
        )
    ]
    child_count = sum(
        1
        for checkpoint in checkpoints
        if checkpoint.parent_config is not None
        and checkpoint.parent_config["configurable"].get("checkpoint_id")
        == input_checkpoint_id
    )
    assert child_count == 2
    assert len(outputs) == 2

    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    for assistant_run_id in assistant_run_ids:
        ref = await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_run_id=assistant_run_id,
        )
        ancestry = [
            checkpoint
            async for checkpoint in iter_checkpoint_ancestry(
                checkpointer=checkpointer,
                thread_id=thread_id,
                head_checkpoint_id=ref.checkpoint_id,
            )
        ]
        assert ancestry[0].assistant_ref() == ref
        assert ancestry[-1].checkpoint_id == input_checkpoint_id
        assert ancestry[-1].is_turn_input


@pytest.mark.parametrize(
    "suffix_messages",
    [
        pytest.param((AIMessage(content="assistant output"),), id="assistant"),
        pytest.param(
            (
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_source",
                            "args": {"source": "project", "reference": "paper.pdf"},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ),
            id="tool-call",
        ),
        pytest.param(
            (ToolMessage(content="tool output", tool_call_id="call-1"),),
            id="tool-result",
        ),
        pytest.param(
            (
                AIMessage(
                    content=[{"type": "reasoning", "reasoning": "private reasoning"}]
                ),
            ),
            id="reasoning",
        ),
        pytest.param((SystemMessage(content="late system context"),), id="system"),
        pytest.param((HumanMessage(content="unrelated human"),), id="human"),
        pytest.param(
            (
                AIMessage(content="hidden assistant output"),
                HumanMessage(content="question", id="OWNING_HUMAN_ID"),
            ),
            id="duplicate-owning-human-after-output",
        ),
    ],
)
async def test_turn_input_checkpoint_rejects_state_after_owning_human(
    suffix_messages: tuple[BaseMessage, ...],
) -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_message_id = uuid4()
    checkpoint_id = "contaminated-input"
    suffix_messages = tuple(
        message.model_copy(update={"id": str(human_message_id)}, deep=True)
        if message.id == "OWNING_HUMAN_ID"
        else message
        for message in suffix_messages
    )
    checkpoint = CheckpointTuple(
        config={
            "configurable": {
                "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint_id,
            }
        },
        checkpoint={
            "channel_values": {
                "messages": [
                    HumanMessage(content="question", id=str(human_message_id)),
                    *suffix_messages,
                ]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_CHECKPOINT_KIND_METADATA_KEY: PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
            CHAT_HUMAN_MESSAGE_ID_METADATA_KEY: str(human_message_id),
        },
    )

    class _Checkpointer:
        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    human_message = ChatMessage(
        id=human_message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        parts_json=message_parts_to_storage(
            human_message_parts(message_id=human_message_id, text="question")
        ),
        search_text="question",
        canonical_index=0,
        metadata_json=None,
        input_checkpoint_id=checkpoint_id,
        turn_id=turn_id,
    )

    with pytest.raises(CanonicalCheckpointError, match="state is invalid"):
        await PdfChatCheckpointHistory(
            checkpointer=_Checkpointer()  # type: ignore[arg-type]
        ).replay_turn_input_checkpoint(
            thread_id=thread_id,
            human_message=human_message,
            expected_base=None,
            replacement_human_content="edited question",
            allow_clean_root=True,
        )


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
        return ModelResponse(
            result=[
                AIMessage(
                    content="handled",
                    response_metadata={
                        "math_reader_provider_retry_kinds": ["transient_same_route"],
                        "provider_metadata": "preserved",
                    },
                )
            ]
        )

    response = await middleware.awrap_model_call(request, handle)

    if run_context["runModel"] is not model:
        raise AssertionError("Run context retained the wrong model.")
    assert handled_request is not None
    if handled_request.model is not model:
        raise AssertionError("Model middleware received the wrong model.")
    assert response.result[0].content == "handled"
    assert "math_reader_provider_retry_kinds" not in (
        response.result[0].response_metadata
    )
    assert response.result[0].response_metadata["provider_metadata"] == "preserved"
    assert response.result[0].response_metadata[PROVIDER_RETRY_COUNT_METADATA_KEY] == 0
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
    downstream_protocols: list[str] = []

    async def handle(selected_request: ModelRequest) -> ModelResponse:
        nonlocal calls
        calls += 1
        downstream_protocols.append(context["runModelExecutionRef"].api_protocol)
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
    assert downstream_protocols == ["chat_completions", "responses", "responses"]
    assert context["runModel"] is corrected_model
    assert context["runModelExecutionRef"].api_protocol == "responses"
    assert model_execution_ref_from_message(response.result[0]).api_protocol == (
        "responses"
    )
    assert response.result[0].response_metadata[PROVIDER_RETRY_COUNT_METADATA_KEY] == 1
    assert model_execution_ref_from_message(later_response.result[0]).api_protocol == (
        "responses"
    )
    assert (
        later_response.result[0].response_metadata[PROVIDER_RETRY_COUNT_METADATA_KEY]
        == 0
    )


async def test_transient_provider_recovery_retains_aggregate_retry_count(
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
    model = ScriptedToolChatModel(responses=[])
    execution_ref = model_execution_ref_from_route(route)
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=route,
        execution_ref=execution_ref,
    )
    context["runModel"] = model
    context["runModelExecutionRef"] = execution_ref
    request = ModelRequest(
        model=model,
        messages=[HumanMessage(content="question")],
        runtime=Runtime(context=context),
    )
    attempts = 0
    provider_error = Timeout(
        "private provider response",
        model="test-model",
        llm_provider="test-provider",
    )
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )

    async def handle(_selected_request: ModelRequest) -> ModelResponse:
        nonlocal attempts

        async def create_stream() -> AsyncIterator[dict[str, object]]:
            nonlocal attempts
            attempts += 1
            attempt = attempts

            async def stream() -> AsyncIterator[dict[str, object]]:
                if attempt == 1:
                    if False:
                        yield {}
                    raise provider_error
                yield {"choices": [{"delta": {"content": "answer"}}]}

            return stream()

        _ = [
            chunk
            async for chunk in astream_provider_call(
                create_stream,
                retries_after_initial=2,
            )
        ]
        return ModelResponse(result=[AIMessage(content="recovered answer")])

    response = await SelectPdfChatModelMiddleware().awrap_model_call(request, handle)

    assert attempts == 2
    assert response.result[0].response_metadata[PROVIDER_RETRY_COUNT_METADATA_KEY] == 1


async def test_exhausted_provider_retries_emit_sanitized_ordered_diagnostics(
    caplog: pytest.LogCaptureFixture,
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
    model = ScriptedToolChatModel(responses=[])
    execution_ref = model_execution_ref_from_route(route)
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=route,
        execution_ref=execution_ref,
    )
    context["runModel"] = model
    context["runModelExecutionRef"] = execution_ref
    request = ModelRequest(
        model=model,
        messages=[HumanMessage(content="private prompt sentinel")],
        runtime=Runtime(context=context),
    )
    attempts = 0
    private_failure = "api_key=private-credential provider-payload private-prompt"
    provider_error = Timeout(
        private_failure,
        model="test-model",
        llm_provider="test-provider",
    )
    monkeypatch.setattr(
        provider_retry_module,
        "PROVIDER_RETRY_INITIAL_DELAY_SECONDS",
        0,
    )
    caplog.set_level(logging.WARNING, logger="app.observability.diagnostics")

    async def handle(_selected_request: ModelRequest) -> ModelResponse:
        async def create_stream() -> AsyncIterator[dict[str, object]]:
            nonlocal attempts
            attempts += 1

            async def stream() -> AsyncIterator[dict[str, object]]:
                if False:
                    yield {}
                raise provider_error

            return stream()

        _ = [
            chunk
            async for chunk in astream_provider_call(
                create_stream,
                retries_after_initial=2,
            )
        ]
        raise AssertionError("Exhausted stream unexpectedly returned.")

    with pytest.raises(Timeout) as raised:
        await SelectPdfChatModelMiddleware().awrap_model_call(request, handle)

    assert raised.value is provider_error
    assert attempts == 3
    retry_events = [
        event
        for event in diagnostic_events
        if event.event_name == CHAT_PROVIDER_RETRY_EVENT_TYPE
    ]
    assert [event.status for event in retry_events] == [
        ProviderRetryKind.TRANSIENT_SAME_ROUTE.value,
        ProviderRetryKind.TRANSIENT_SAME_ROUTE.value,
    ]
    assert all(event.error_type is None for event in retry_events)
    assert private_failure not in repr(retry_events)
    assert "private prompt sentinel" not in repr(retry_events)
    assert caplog.text.count('"event":"chat.provider_retry"') == 2
    assert private_failure not in caplog.text
    assert "private prompt sentinel" not in caplog.text


@pytest.mark.parametrize("alternate_failure", ["error", "mismatch", "cancel"])
async def test_failed_protocol_alternate_restores_run_model_state(
    monkeypatch: pytest.MonkeyPatch,
    alternate_failure: str,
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
    initial_ref = model_execution_ref_from_route(route)
    context = _pdf_chat_model_call_context(project_id=str(uuid4()))
    context["agentRuntimeOverride"] = AgentRuntimeOverride(
        resolved_route=route,
        execution_ref=initial_ref,
    )
    context["runModel"] = initial_model
    context["runModelExecutionRef"] = initial_ref
    request = ModelRequest(
        model=initial_model,
        messages=[HumanMessage(content="question")],
        runtime=Runtime(context=context),
    )
    calls = 0

    async def handle(_selected_request: ModelRequest) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ProviderProtocolMismatchError(
                ProtocolMismatch("chat_completions", "responses"),
                provider_error=RuntimeError("initial mismatch"),
            )
        assert context["runModel"] is corrected_model
        assert context["runModelExecutionRef"].api_protocol == "responses"
        if alternate_failure == "cancel":
            raise asyncio.CancelledError
        if alternate_failure == "mismatch":
            raise ProviderProtocolMismatchError(
                ProtocolMismatch("responses", "chat_completions"),
                provider_error=RuntimeError("alternate mismatch"),
            )
        raise RuntimeError("alternate failure")

    monkeypatch.setattr(
        "app.chat.agent.pdf_chat.create_chat_model",
        lambda **_kwargs: corrected_model,
    )
    expected_error = (
        asyncio.CancelledError if alternate_failure == "cancel" else RuntimeError
    )

    with pytest.raises(expected_error):
        await SelectPdfChatModelMiddleware(settings=get_settings()).awrap_model_call(
            request,
            handle,
        )

    assert calls == 2
    assert context["runModel"] is initial_model
    assert context["runModelExecutionRef"] is initial_ref
    retry_events = [
        event
        for event in diagnostic_events
        if event.event_name == CHAT_PROVIDER_RETRY_EVENT_TYPE
    ]
    assert [event.status for event in retry_events] == [
        ProviderRetryKind.PROTOCOL_CORRECTION.value
    ]
    assert retry_events[0].error_type is None
    assert not hasattr(retry_events[0], "message")
    assert not hasattr(retry_events[0], "payload")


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


async def test_agent_checkpoints_only_effective_project_retrieval_arguments(
    monkeypatch,
) -> None:
    async def retrieve_context(**kwargs):
        assert kwargs["document_id"] is None
        return [], {"sources": []}

    monkeypatch.setattr(
        "app.chat.agent.tool.registration.retrieve_project_context_impl",
        retrieve_context,
    )

    async def authorize_tools(tools, **_kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorize_tools,
    )
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {
                            "query": "descent",
                            "scope": "project",
                            "document_id": "ignored-document",
                        },
                        "id": "call-project-retrieval",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="No matching evidence was found."),
        ]
    )
    agent = create_pdf_chat_agent(
        model=model,
        checkpointer=create_memory_checkpointer(),
    )
    config = {"configurable": {"thread_id": "canonical-project-retrieval"}}

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="Search the project")]},
        config=config,
        context=_pdf_chat_model_call_context(project_id=str(uuid4())),
    )
    snapshot = await agent.aget_state(config)

    result_call = next(
        message
        for message in result["messages"]
        if isinstance(message, AIMessage) and message.tool_calls
    )
    checkpoint_call = next(
        message
        for message in snapshot.values["messages"]
        if isinstance(message, AIMessage) and message.tool_calls
    )
    expected_args = {"query": "descent", "scope": "project"}
    assert result_call.tool_calls[0]["args"] == expected_args
    assert checkpoint_call.tool_calls[0]["args"] == expected_args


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


async def test_agent_binds_only_public_and_custom_tools(session_factory) -> None:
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
        "read_source",
        "custom_lookup",
    } <= bound_tool_names


async def test_agent_loop_recovers_uses_multiple_tool_families_and_continues(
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
    await _seed_ready_document(
        session_factory,
        document["id"],
        markdown="First evidence line.\nSecond evidence line.\nThird evidence line.",
    )

    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_source",
                        "args": {},
                        "id": "call-invalid-read",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_project_context",
                        "args": {"query": "theorem statement", "scope": "project"},
                        "id": "call-retrieve",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_source",
                        "args": {
                            "source": "project",
                            "reference": "scoped.pdf",
                            "offset": 1,
                            "limit": 1,
                        },
                        "id": "call-read-first",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_source",
                        "args": {
                            "source": "project",
                            "reference": "scoped.pdf",
                            "offset": 2,
                            "limit": 1,
                        },
                        "id": "call-read-continuation",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The theorem is confirmed [source:chunk-1]."),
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
    assert [
        (message.name, message.status, message.tool_call_id)
        for message in tool_messages
    ] == [
        ("read_source", "error", "call-invalid-read"),
        ("retrieve_project_context", "success", "call-retrieve"),
        ("read_source", "success", "call-read-first"),
        ("read_source", "success", "call-read-continuation"),
    ]
    assert "First evidence line." in tool_messages[1].content
    first_read = json.loads(tool_messages[2].content)
    continued_read = json.loads(tool_messages[3].content)
    assert first_read == {
        "next_offset": 2,
        "source": "project",
        "title": "paper",
        "text": "First evidence line.",
    }
    assert continued_read == {
        "next_offset": 3,
        "source": "project",
        "title": "paper",
        "text": "Second evidence line.",
    }
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == (
        "The theorem is confirmed [source:chunk-1]."
    )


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
                        "args": {"query": "theorem statement", "scope": "project"},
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

    async def deterministic_generate(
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

    monkeypatch.setattr(ZaiChatModel, "_agenerate", deterministic_generate)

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
