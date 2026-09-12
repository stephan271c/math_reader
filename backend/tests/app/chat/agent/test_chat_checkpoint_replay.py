from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import PrivateAttr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.streaming.response as chat_streaming_response_module
import tests.app.chat_agent_helpers as chat_agent_helpers
from tests.app.chat.agent.checkpoint_test_support import create_test_checkpoint_history
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    pdf_chat_agent_config,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.enums import ChatMessageRole
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.execution import RetainedChatRunExecution
from app.chat.runs.service import CanonicalRunBase, ChatRunService
from app.chat.streaming.response import stream_chat_run
from app.llm_registry.provenance import (
    ModelExecutionRef,
    environment_model_execution_ref,
)

from tests.app.chat.agent.checkpoint_test_support import (
    _assistant_row,
    _chat_context,
    _checkpoint_messages,
    _run_turn,
)
from tests.app.chat_message_test_support import stage_synthetic_chat_message
from tests.app.chat_request_helpers import chat_run_settings, chat_submit_command
from tests.app.chat_run_service_helpers import seed_rich_checkpoint_turn
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    compile_test_pdf_chat_agent,
    create_test_pdf_chat_agent,
)
from tests.app.factories import AppTestFactory


@pytest.fixture(autouse=True)
def _bind_agent_database(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Keep genuine graph helpers on the test-owned PostgreSQL transaction."""

    monkeypatch.setattr(
        chat_agent_helpers,
        "get_session_factory",
        lambda: session_factory,
    )


@tool
def checkpoint_lookup(query: str) -> str:
    """Return deterministic data for checkpoint replay tests."""

    return f"Checkpoint lookup result for {query}."


class _CheckpointToolMiddleware(AgentMiddleware):
    tools = [checkpoint_lookup]


class _HistoryCapturingChatModel(BaseChatModel):
    response: AIMessage
    _requests: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "checkpoint-history-capturing-model"

    @property
    def requests(self) -> list[list[BaseMessage]]:
        return self._requests

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self._requests.append([message.model_copy(deep=True) for message in messages])
        return ChatResult(
            generations=[ChatGeneration(message=self.response.model_copy(deep=True))]
        )

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        del tools, tool_choice, kwargs
        return self


@dataclass(frozen=True, slots=True)
class _ExecutionRefModelResolver:
    models: dict[str, BaseChatModel]

    @property
    def initial_model(self) -> BaseChatModel:
        return next(iter(self.models.values()))

    def resolve(self, context: PdfChatModelCallContext) -> BaseChatModel:
        execution_ref = context["agentRuntimeOverride"].execution_ref
        assert execution_ref is not None
        return self.models[execution_ref.compatibility.adapter_family]


class _NoopTimingRecorder:
    async def record(self, _event: object) -> None:
        return None


def _context_for_execution_ref(
    execution_ref: ModelExecutionRef,
) -> PdfChatModelCallContext:
    context = _chat_context()
    context["agentRuntimeOverride"] = AgentRuntimeOverride(execution_ref=execution_ref)
    return context


async def _run_tool_turn(
    checkpointer: BaseCheckpointSaver,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: str,
    turn_id: str,
    checkpoint_id: str,
    assistant_run_id: str,
) -> None:
    model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "checkpoint_lookup",
                        "args": {"query": "bounded rewind"},
                        "id": "call-checkpoint-lookup",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Canonical tool-backed answer."),
        ]
    )
    agent = create_test_pdf_chat_agent(
        model=model,
        checkpointer=checkpointer,
        session_factory=session_factory,
        middleware=[_CheckpointToolMiddleware()],
    )
    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Use the checkpoint lookup tool.",
                    id=str(uuid4()),
                )
            ]
        },
        config=pdf_chat_agent_config(
            thread_id,
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            assistant_run_id=assistant_run_id,
        ),
        context=_chat_context(),
    )


async def test_submit_stream_lowers_the_exact_selected_rich_checkpoint(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
    route_a = environment_model_execution_ref(
        provider="openai",
        model="test-chat-model",
        adapter_family="openai",
    )
    route_b = environment_model_execution_ref(
        provider="anthropic",
        model="claude-b",
        adapter_family="anthropic",
    )
    model_a = _HistoryCapturingChatModel(
        response=AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "a-private"},
                {"type": "text", "text": "A answer"},
            ],
            additional_kwargs={"reasoning_content": "a-private"},
            response_metadata={"provider_response_id": "a-response"},
        )
    )
    model_b = _HistoryCapturingChatModel(
        response=AIMessage(
            content=[
                {"type": "thinking", "thinking": "b-private"},
                {"type": "text", "text": "B answer"},
            ],
            additional_kwargs={"encrypted_content": "b-ciphertext"},
            response_metadata={"provider_response_id": "b-response"},
        )
    )
    agent = compile_test_pdf_chat_agent(
        model_resolver=_ExecutionRefModelResolver(
            {"openai": model_a, "anthropic": model_b}
        ),
        checkpointer=checkpointer,
        session_factory=session_factory,
    )
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        first = await ChatRunService(
            session,
            history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="SELECTED_FIRST_QUESTION"),
        )
        await session.commit()

    first_assistant_id = uuid4()
    await agent.ainvoke(
        first.agent_input,
        config=pdf_chat_agent_config(
            str(thread_id),
            turn_id=str(first.turn_id),
            assistant_run_id=str(first_assistant_id),
        ),
        context=_context_for_execution_ref(route_a),
    )
    first_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first.turn_id,
        assistant_run_id=first_assistant_id,
    )
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=first_assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="FIRST_SQL_UI_ONLY",
            turn_id=first.turn_id,
            canonical_index=1,
            metadata_json={"checkpoint_id": first_ref.checkpoint_id},
        )
        await session.commit()

    async with session_factory() as session:
        second = await ChatRunService(
            session,
            history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="SELECTED_SECOND_QUESTION"),
        )
        await session.commit()

    second_assistant_id = uuid4()
    await agent.ainvoke(
        second.agent_input,
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=first_ref.checkpoint_id,
            turn_id=str(second.turn_id),
            assistant_run_id=str(second_assistant_id),
        ),
        context=_context_for_execution_ref(route_b),
    )
    second_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=second.turn_id,
        assistant_run_id=second_assistant_id,
    )
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=second_assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="SECOND_SQL_UI_ONLY",
            turn_id=second.turn_id,
            canonical_index=3,
            metadata_json={"checkpoint_id": second_ref.checkpoint_id},
        )
        await session.commit()

    selected_checkpoint = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=second_ref.checkpoint_id,
    )
    selected_before = deepcopy(selected_checkpoint)

    rogue_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=uuid4(),
        human_message_id=uuid4(),
        assistant_message_id=uuid4(),
        human_content="ROGUE_RAW_LATEST_QUESTION",
        assistant_message=AIMessage(content="ROGUE_RAW_LATEST_ANSWER"),
        checkpoint_ref=second_ref,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="PRODUCTION_SUBMIT_CONTINUATION"),
        )

    assert prepared.canonical_base == CanonicalRunBase.checkpoint(second_ref)
    assert prepared.canonical_base.checkpoint_ref != rogue_ref

    async def persist_assistant(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        chat_streaming_response_module,
        "persist_assistant_message",
        persist_assistant,
    )
    _ = [
        chunk
        async for chunk in stream_chat_run(
            agent=agent,
            diagnostic_recorder=_NoopTimingRecorder(),
            request_id="req-selection-to-lowering",
            prepared=prepared,
            checkpoint_history=history,
            execution=RetainedChatRunExecution(),
        )
    ]

    third_request = model_a.requests[-1]
    assistant_history = [
        message for message in third_request if isinstance(message, AIMessage)
    ]
    assert len(assistant_history) == 2
    assert assistant_history[0].content == [
        {"type": "reasoning", "reasoning": "a-private"},
        {"type": "text", "text": "A answer"},
    ]
    assert assistant_history[0].additional_kwargs == {"reasoning_content": "a-private"}
    assert assistant_history[0].response_metadata["provider_response_id"] == (
        "a-response"
    )
    assert assistant_history[1].content == [{"type": "text", "text": "B answer"}]
    assert assistant_history[1].additional_kwargs == {}
    assert "provider_response_id" not in assistant_history[1].response_metadata
    assert [
        message.content
        for message in third_request
        if isinstance(message, HumanMessage)
    ] == [
        "SELECTED_FIRST_QUESTION",
        "SELECTED_SECOND_QUESTION",
        "PRODUCTION_SUBMIT_CONTINUATION",
    ]
    request_repr = repr(third_request)
    assert request_repr.count("A answer") == 1
    assert request_repr.count("B answer") == 1
    assert "b-private" not in request_repr
    assert "b-ciphertext" not in request_repr
    assert "b-response" not in request_repr
    assert "ROGUE_RAW_LATEST" not in request_repr
    assert "FIRST_SQL_UI_ONLY" not in request_repr
    assert "SECOND_SQL_UI_ONLY" not in request_repr
    assert (
        await _checkpoint_messages(
            checkpointer,
            thread_id=str(thread_id),
            checkpoint_id=second_ref.checkpoint_id,
        )
        == selected_before
    )


async def test_tool_turn_replay_uses_prior_accepted_state_and_only_human_input(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
    thread_id, first_turn_id, first_assistant_id, turn_id, assistant_id = (
        uuid4() for _ in range(5)
    )
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        assistant_run_id=str(first_assistant_id),
        content="Prior accepted question",
    )
    base = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )
    await _run_tool_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        assistant_run_id=str(assistant_id),
        checkpoint_id=base.checkpoint_id,
    )
    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id, turn_id=turn_id, assistant_run_id=assistant_id
    )
    messages = await history.messages_for_checkpoint(thread_id=thread_id, ref=ref)
    human = next(
        message for message in reversed(messages) if isinstance(message, HumanMessage)
    )
    assert any(isinstance(message, ToolMessage) for message in messages)
    replay = await history.replay_turn_input(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_id=assistant_id,
            checkpoint_id=ref.checkpoint_id,
        ),
        human_message_id=UUID(human.id),
        expected_base=base,
    )
    assert [message.content for message in replay] == [
        "Use the checkpoint lookup tool."
    ]
    assert isinstance(replay[0], HumanMessage)
