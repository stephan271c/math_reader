from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from tests.app.chat_agent_helpers import create_test_pdf_chat_agent, EchoChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.compaction import (
    PdfChatCompactionLimitError,
    is_compaction_memory,
)
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.checkpoints import CanonicalCheckpointError
from app.chat.context.snapshot import ChatContextRunAccumulator
from app.chat.context.types import PdfChatModelCallContext
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.provenance import environment_model_execution_ref
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat.agent.checkpoint_test_support import _checkpoint_messages


@pytest.fixture(autouse=True)
def authorize(monkeypatch):
    async def authorized(tools, **kwargs):
        return list(tools)

    monkeypatch.setattr(
        "app.chat.agent.external_source_authorization.authorized_model_tools",
        authorized,
    )


class _CheckpointCompactionModel(EchoChatModel):
    assistant_id: str
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "checkpoint-compaction-test"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        self.calls.append(messages)
        if messages and messages[0].text.startswith("You compact older PDF-chat"):
            output = AIMessage(content="durable summary")
        else:
            output = AIMessage(content="canonical answer", id=self.assistant_id)
        return ChatResult(generations=[ChatGeneration(message=output)])


def _history() -> list[BaseMessage]:
    return [
        SystemMessage(content="base PDF/tool/citation instructions"),
        HumanMessage(content="old one " + "a" * 500, id=str(uuid4())),
        AIMessage(content="answer one " + "b" * 60_000, id=str(uuid4())),
        HumanMessage(content="old two " + "c" * 500, id=str(uuid4())),
        AIMessage(content="answer two " + "d" * 500, id=str(uuid4())),
        HumanMessage(content="old three " + "e" * 500, id=str(uuid4())),
        AIMessage(content="answer three " + "f" * 500, id=str(uuid4())),
        HumanMessage(content="current request", id=str(uuid4())),
    ]


def _context(
    *,
    thread_id: UUID,
    turn_id: UUID,
    assistant_id: UUID,
    messages: list[BaseMessage],
    threshold: int | None = None,
) -> PdfChatModelCallContext:
    accumulator = ChatContextRunAccumulator()
    projected = accumulator.estimate_request_tokens(
        type(
            "RequestProjection",
            (),
            {"messages": messages, "system_message": None, "tools": []},
        )()
    )
    route = ResolvedLlmRoute(
        provider_slug="test",
        adapter_family="test",
        remote_model_id="checkpoint-model",
        base_url="https://example.test/v1",
        api_key_secret=ApiKeySecret("secret"),
        model_context=ResolvedModelContext(
            1_000_000,
            projected if threshold is None else threshold,
            "override",
        ),
    )
    execution_ref = environment_model_execution_ref(
        provider="test",
        model="checkpoint-model",
        adapter_family="test",
    )
    return {
        "project_id": str(uuid4()),
        "currentPdf": {},
        "agentRuntimeOverride": AgentRuntimeOverride(
            resolved_route=route,
            execution_ref=execution_ref,
        ),
        "correlationRequestId": "req-checkpoint-compaction",
        "correlationThreadId": str(thread_id),
        "correlationChatMessageId": str(assistant_id),
        "correlationChatTurnId": str(turn_id),
        "runModelExecutionRef": execution_ref,
        "contextAccumulator": accumulator,
    }


async def test_compacted_checkpoint_reloads_and_forks_without_mutating_source() -> None:
    checkpointer = create_memory_checkpointer()
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    target_assistant_id = uuid4()
    messages = _history()
    current_human_id = UUID(str(messages[-1].id))
    target_human_id = uuid4()
    model = _CheckpointCompactionModel(assistant_id=str(assistant_id))
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)

    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    forker = PdfChatCheckpointForker(agent=agent, checkpoint_history=history)

    result = await agent.ainvoke(
        {"messages": messages},
        config=pdf_chat_agent_config(
            str(source_thread_id),
            turn_id=str(turn_id),
            assistant_run_id=str(assistant_id),
        ),
        context=_context(
            thread_id=source_thread_id,
            turn_id=turn_id,
            assistant_id=assistant_id,
            messages=messages,
        ),
    )
    source_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )
    source_before_fork = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=source_ref.checkpoint_id,
    )

    copied_ref = await forker.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        canonical_ref=source_ref,
        message_id_map={
            current_human_id: target_human_id,
            assistant_id: target_assistant_id,
        },
    )
    copied = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=copied_ref.checkpoint_id,
    )
    source_after_fork = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=source_ref.checkpoint_id,
    )

    assert result["messages"] == source_before_fork
    assert source_before_fork[:-1] == messages
    assert source_after_fork == source_before_fork
    assert copied[-2].id == str(target_human_id)
    assert copied[-1].id == str(target_assistant_id)
    source_state = await history.state_for_checkpoint(
        thread_id=source_thread_id, ref=source_ref
    )
    target_state = await history.state_for_checkpoint(
        thread_id=target_thread_id, ref=copied_ref
    )
    assert (
        source_state.values[SUMMARIZATION_EVENT_KEY]
        == target_state.values[SUMMARIZATION_EVENT_KEY]
    )
    assert source_state.values["files"] == target_state.values["files"]
    effective = await history.model_messages_for_checkpoint(
        thread_id=target_thread_id, ref=copied_ref
    )
    assert sum(is_compaction_memory(message) for message in effective) == 1
    assert all(not m.text.startswith("answer one") for m in effective)
    assert effective[0] == messages[0]
    # A fresh graph can continue the independent fork after source deletion.
    await checkpointer.adelete_thread(str(source_thread_id))
    reopened = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    reopened_history = PdfChatCheckpointHistory(
        agent=reopened, checkpointer=checkpointer
    )
    assert (
        await reopened_history.model_messages_for_checkpoint(
            thread_id=target_thread_id, ref=copied_ref
        )
        == effective
    )
    assert (await reopened.aget_state(target_state.config)).values[
        "files"
    ] == target_state.values["files"]
    await reopened.ainvoke(
        {"messages": [HumanMessage("Continue the fork.")]},
        target_state.config,
        context=_context(
            thread_id=target_thread_id,
            turn_id=uuid4(),
            assistant_id=uuid4(),
            messages=[],
            threshold=1_000_000,
        ),
    )
    assert any(is_compaction_memory(message) for message in model.calls[-1])
    assert all(not message.text.startswith("answer one") for message in model.calls[-1])


async def test_oversized_current_turn_leaves_canonical_checkpoint_unchanged() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    first_turn_id = uuid4()
    first_assistant_id = uuid4()
    model = _CheckpointCompactionModel(assistant_id=str(first_assistant_id))
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    history = PdfChatCheckpointHistory(agent=agent, checkpointer=checkpointer)
    initial_messages = [
        SystemMessage(content="base instructions"),
        HumanMessage(content="first request", id=str(uuid4())),
    ]
    await agent.ainvoke(
        {"messages": initial_messages},
        config=pdf_chat_agent_config(
            str(thread_id),
            turn_id=str(first_turn_id),
            assistant_run_id=str(first_assistant_id),
        ),
        context=_context(
            thread_id=thread_id,
            turn_id=first_turn_id,
            assistant_id=first_assistant_id,
            messages=initial_messages,
            threshold=1_000_000,
        ),
    )
    canonical_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )
    canonical_before = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=canonical_ref.checkpoint_id,
    )
    oversized_current = HumanMessage(
        content="oversized current request " + "x" * 40_000,
        id=str(uuid4()),
    )
    second_turn_id = uuid4()
    second_assistant_id = uuid4()

    with pytest.raises(PdfChatCompactionLimitError):
        await agent.ainvoke(
            {"messages": [oversized_current]},
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=canonical_ref.checkpoint_id,
                turn_id=str(second_turn_id),
                assistant_run_id=str(second_assistant_id),
            ),
            context=_context(
                thread_id=thread_id,
                turn_id=second_turn_id,
                assistant_id=second_assistant_id,
                messages=[*canonical_before, oversized_current],
                threshold=100,
            ),
        )

    canonical_after = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=canonical_ref.checkpoint_id,
    )
    assert (
        await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id,
            turn_id=first_turn_id,
            assistant_run_id=first_assistant_id,
        )
        == canonical_ref
    )
    with pytest.raises(
        CanonicalCheckpointError, match="completed assistant checkpoint is unavailable"
    ):
        await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id,
            turn_id=second_turn_id,
            assistant_run_id=second_assistant_id,
        )
    assert canonical_after == canonical_before
