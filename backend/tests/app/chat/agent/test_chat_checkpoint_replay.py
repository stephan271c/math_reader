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
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple
from pydantic import PrivateAttr

from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    CHAT_TURN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.models import ChatMessage
from app.chat.context.types import PdfChatModelCallContext
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.llm_registry.provenance import (
    ModelExecutionRef,
    environment_model_execution_ref,
)


from tests.app.chat.agent.checkpoint_test_support import (
    _CheckpointReadProxy,
    _assistant_row,
    _chat_context,
    _checkpoint_messages,
    _run_turn,
)
from tests.app.chat_agent_helpers import (
    ScriptedToolChatModel,
    compile_test_pdf_chat_agent,
    create_test_pdf_chat_agent,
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
        return self.models[execution_ref.adapter_family]


def _context_for_execution_ref(
    execution_ref: ModelExecutionRef,
) -> PdfChatModelCallContext:
    context = _chat_context()
    context["agentRuntimeOverride"] = AgentRuntimeOverride(execution_ref=execution_ref)
    return context


async def _run_tool_turn(
    checkpointer: BaseCheckpointSaver,
    *,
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


async def _two_turn_canonical_branch() -> tuple[
    BaseCheckpointSaver,
    UUID,
    UUID,
    str,
    str,
    ChatMessage,
]:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()
    first_assistant_id = uuid4()
    second_assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        content="First question",
        assistant_run_id=str(first_assistant_id),
    )
    first_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(second_turn_id),
        content="Second question",
        checkpoint_id=first_ref.checkpoint_id,
        assistant_run_id=str(second_assistant_id),
    )
    second_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=second_turn_id,
        assistant_run_id=second_assistant_id,
    )
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=second_turn_id,
        assistant_id=second_assistant_id,
        checkpoint_id=second_ref.checkpoint_id,
    )
    return (
        checkpointer,
        thread_id,
        second_turn_id,
        first_ref.checkpoint_id,
        second_ref.checkpoint_id,
        assistant,
    )


async def test_branch_replay_lowers_the_exact_selected_rich_checkpoint() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    route_a = environment_model_execution_ref(
        provider="zai",
        model="glm-a",
        adapter_family="zai",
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
            {"zai": model_a, "anthropic": model_b}
        ),
        checkpointer=checkpointer,
    )
    thread_id = uuid4()

    first_human_id = uuid4()
    first_turn_id = uuid4()
    first_assistant_id = uuid4()
    await agent.ainvoke(
        {"messages": [HumanMessage(content="First", id=str(first_human_id))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            turn_id=str(first_turn_id),
            assistant_run_id=str(first_assistant_id),
        ),
        context=_context_for_execution_ref(route_a),
    )
    first_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )

    second_human_id = uuid4()
    second_turn_id = uuid4()
    second_assistant_id = uuid4()
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Second", id=str(second_human_id))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=first_ref.checkpoint_id,
            turn_id=str(second_turn_id),
            assistant_run_id=str(second_assistant_id),
        ),
        context=_context_for_execution_ref(route_b),
    )
    second_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=second_turn_id,
        assistant_run_id=second_assistant_id,
    )
    selected_checkpoint = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=second_ref.checkpoint_id,
    )
    selected_before = deepcopy(selected_checkpoint)

    third_turn_id = uuid4()
    third_assistant_id = uuid4()
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Third", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=second_ref.checkpoint_id,
            turn_id=str(third_turn_id),
            assistant_run_id=str(third_assistant_id),
        ),
        context=_context_for_execution_ref(route_a),
    )

    third_request = model_a.requests[-1]
    assistant_history = [
        message for message in third_request if isinstance(message, AIMessage)
    ]
    assert assistant_history[0].content == [
        {"type": "reasoning", "reasoning": "a-private"},
        {"type": "text", "text": "A answer"},
    ]
    assert assistant_history[0].additional_kwargs == {"reasoning_content": "a-private"}
    assert assistant_history[1].content == [{"type": "text", "text": "B answer"}]
    assert assistant_history[1].additional_kwargs == {}
    assert [
        message.content
        for message in third_request
        if isinstance(message, HumanMessage)
    ] == [
        "First",
        "Second",
        "Third",
    ]
    assert (
        await _checkpoint_messages(
            checkpointer,
            thread_id=str(thread_id),
            checkpoint_id=second_ref.checkpoint_id,
        )
        == selected_before
    )

    replay_turn_id = uuid4()
    replay_assistant_id = uuid4()
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Replace second", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            str(thread_id),
            checkpoint_id=first_ref.checkpoint_id,
            turn_id=str(replay_turn_id),
            assistant_run_id=str(replay_assistant_id),
        ),
        context=_context_for_execution_ref(route_a),
    )

    replay_request = model_a.requests[-1]
    assert [
        message.content
        for message in replay_request
        if isinstance(message, HumanMessage)
    ] == ["First", "Replace second"]
    assert all(
        message.content != [{"type": "text", "text": "B answer"}]
        for message in replay_request
        if isinstance(message, AIMessage)
    )

    fork_thread_id = uuid4()
    copied_first_human_id = uuid4()
    copied_first_assistant_id = uuid4()
    copied_second_human_id = uuid4()
    copied_second_assistant_id = uuid4()
    fork_ref = await PdfChatCheckpointForker(
        checkpointer=checkpointer
    ).fork_thread_at_assistant_turn(
        source_thread_id=thread_id,
        target_thread_id=fork_thread_id,
        canonical_ref=second_ref,
        message_id_map={
            first_human_id: copied_first_human_id,
            first_assistant_id: copied_first_assistant_id,
            second_human_id: copied_second_human_id,
            second_assistant_id: copied_second_assistant_id,
        },
    )
    assert fork_ref.producer_assistant_run_id == copied_second_assistant_id
    fork_checkpoint = await _checkpoint_messages(
        checkpointer,
        thread_id=str(fork_thread_id),
        checkpoint_id=fork_ref.checkpoint_id,
    )
    assert [message.content for message in fork_checkpoint] == [
        message.content for message in selected_checkpoint
    ]
    assert [
        message.id for message in fork_checkpoint if isinstance(message, HumanMessage)
    ] == [
        str(copied_first_human_id),
        str(copied_second_human_id),
    ]

    fork_turn_id = uuid4()
    fork_assistant_id = uuid4()
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Fork continuation", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            str(fork_thread_id),
            checkpoint_id=fork_ref.checkpoint_id,
            turn_id=str(fork_turn_id),
            assistant_run_id=str(fork_assistant_id),
        ),
        context=_context_for_execution_ref(route_a),
    )
    fork_request = model_a.requests[-1]
    fork_assistant_history = [
        message for message in fork_request if isinstance(message, AIMessage)
    ]
    assert fork_assistant_history[0].additional_kwargs == {
        "reasoning_content": "a-private"
    }
    assert fork_assistant_history[1].content == [{"type": "text", "text": "B answer"}]
    assert fork_assistant_history[1].additional_kwargs == {}
    assert (
        await _checkpoint_messages(
            checkpointer,
            thread_id=str(thread_id),
            checkpoint_id=second_ref.checkpoint_id,
        )
        == selected_before
    )


async def test_latest_turn_replay_base_returns_clean_root_for_first_turn() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="First question",
        assistant_run_id=str(assistant_id),
    )

    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    tracking_checkpointer = _CheckpointReadProxy(checkpointer, lambda item: item)
    checkpoint_ref = await PdfChatCheckpointHistory(
        checkpointer=tracking_checkpointer
    ).latest_turn_replay_base(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_id=assistant_id,
            checkpoint_id=ref.checkpoint_id,
        ),
    )

    assert checkpoint_ref is None
    assert tracking_checkpointer.get_tuple_checkpoint_ids.count(ref.checkpoint_id) == 1


async def test_latest_turn_replay_base_returns_previous_assistant_for_second_turn() -> (
    None
):
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()
    first_assistant_id = uuid4()
    second_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        content="First question",
        assistant_run_id=str(first_assistant_id),
    )
    first_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(second_turn_id),
        content="Second question",
        checkpoint_id=first_ref.checkpoint_id,
        assistant_run_id=str(second_assistant_id),
    )
    second_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=second_turn_id,
        assistant_run_id=second_assistant_id,
    )

    checkpoint_ref = await history.latest_turn_replay_base(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=second_turn_id,
            assistant_id=second_assistant_id,
            checkpoint_id=second_ref.checkpoint_id,
        ),
    )

    assert checkpoint_ref == first_ref
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_ref.checkpoint_id,
    )
    assert [message.content for message in messages] == [
        "First question",
        "Echo: First question",
    ]


async def _latest_turn_rewind_reads(
    turn_count: int,
) -> tuple[
    list[str | None],
    CanonicalCheckpointRef,
    list[BaseMessage],
    list[BaseMessage],
]:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    refs: list[CanonicalCheckpointRef] = []
    checkpoint_id = None
    prior_turn_contents = [
        *(f"Older question {index + 1}" for index in range(turn_count - 2)),
        "Question immediately before the tool turn",
    ]
    for content in prior_turn_contents:
        turn_id = uuid4()
        assistant_id = uuid4()
        await _run_turn(
            checkpointer,
            thread_id=str(thread_id),
            turn_id=str(turn_id),
            content=content,
            checkpoint_id=checkpoint_id,
            assistant_run_id=str(assistant_id),
        )
        ref = await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_run_id=assistant_id,
        )
        refs.append(ref)
        checkpoint_id = ref.checkpoint_id

    target_turn_id = uuid4()
    target_assistant_id = uuid4()
    assert checkpoint_id is not None
    await _run_tool_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(target_turn_id),
        checkpoint_id=checkpoint_id,
        assistant_run_id=str(target_assistant_id),
    )
    target_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=target_turn_id,
        assistant_run_id=target_assistant_id,
    )

    target_checkpoint_tails: list[BaseMessage] = []
    async for checkpoint in checkpointer.alist(pdf_chat_agent_config(str(thread_id))):
        if checkpoint.metadata.get(CHAT_TURN_ID_METADATA_KEY) != str(target_turn_id):
            continue
        messages = checkpoint.checkpoint.get("channel_values", {}).get("messages", [])
        if (
            isinstance(messages, list)
            and messages
            and isinstance(messages[-1], BaseMessage)
        ):
            target_checkpoint_tails.append(messages[-1])
    target_checkpoint_tails.reverse()

    tracking_checkpointer = _CheckpointReadProxy(checkpointer, lambda item: item)
    predecessor = await PdfChatCheckpointHistory(
        checkpointer=tracking_checkpointer
    ).latest_turn_replay_base(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=target_turn_id,
            assistant_id=target_assistant_id,
            checkpoint_id=target_ref.checkpoint_id,
        ),
    )

    assert predecessor == refs[-1]
    predecessor_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=predecessor.checkpoint_id,
    )
    return (
        tracking_checkpointer.get_tuple_checkpoint_ids,
        predecessor,
        predecessor_messages,
        target_checkpoint_tails,
    )


async def test_latest_turn_replay_base_reads_only_tool_rich_turn_suffix() -> None:
    (
        short_reads,
        short_predecessor,
        short_predecessor_messages,
        short_checkpoint_tails,
    ) = await _latest_turn_rewind_reads(2)
    (
        long_reads,
        long_predecessor,
        long_predecessor_messages,
        long_checkpoint_tails,
    ) = await _latest_turn_rewind_reads(8)

    assert len(long_reads) == len(short_reads)
    assert short_reads[-1] == short_predecessor.checkpoint_id
    assert long_reads[-1] == long_predecessor.checkpoint_id
    assert [message.content for message in short_predecessor_messages] == [
        "Question immediately before the tool turn",
        "Echo: Question immediately before the tool turn",
    ]
    assert [message.content for message in long_predecessor_messages[-2:]] == [
        "Question immediately before the tool turn",
        "Echo: Question immediately before the tool turn",
    ]

    for checkpoint_tails in (short_checkpoint_tails, long_checkpoint_tails):
        tool_call_index = next(
            index
            for index, message in enumerate(checkpoint_tails)
            if isinstance(message, AIMessage)
            and any(
                call.get("id") == "call-checkpoint-lookup"
                for call in message.tool_calls
            )
        )
        tool_result_index = next(
            index
            for index, message in enumerate(checkpoint_tails)
            if isinstance(message, ToolMessage)
            and message.tool_call_id == "call-checkpoint-lookup"
        )
        final_answer_index = next(
            index
            for index, message in enumerate(checkpoint_tails)
            if isinstance(message, AIMessage)
            and message.content == "Canonical tool-backed answer."
        )
        assert tool_call_index < tool_result_index < final_answer_index


async def test_latest_turn_replay_derives_turn_from_canonical_assistant() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Canonical question",
        assistant_run_id=str(assistant_id),
    )
    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )
    tracking_checkpointer = _CheckpointReadProxy(checkpointer, lambda item: item)

    selected_turn_id = uuid4()
    with pytest.raises(CanonicalCheckpointError, match="turn is invalid"):
        await PdfChatCheckpointHistory(
            checkpointer=tracking_checkpointer
        ).latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=_assistant_row(
                thread_id=thread_id,
                turn_id=selected_turn_id,
                assistant_id=assistant_id,
                checkpoint_id=ref.checkpoint_id,
            ),
        )

    assert tracking_checkpointer.get_tuple_checkpoint_ids == [ref.checkpoint_id]


@pytest.mark.parametrize("corruption", ["thread", "namespace", "non_ai"])
async def test_latest_turn_replay_base_rejects_invalid_predecessor(
    corruption: str,
) -> None:
    (
        checkpointer,
        thread_id,
        _target_turn_id,
        predecessor_id,
        _head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def corrupt_predecessor(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != predecessor_id:
            return checkpoint
        if corruption == "thread":
            config = deepcopy(checkpoint.config)
            config["configurable"]["thread_id"] = "pdf_chat_agent_v2:wrong-thread"
            return checkpoint._replace(config=config)
        if corruption == "namespace":
            config = deepcopy(checkpoint.config)
            config["configurable"]["checkpoint_ns"] = "wrong-namespace"
            return checkpoint._replace(config=config)
        state = deepcopy(checkpoint.checkpoint)
        state["channel_values"]["messages"][-1] = HumanMessage(content="not AI")
        return checkpoint._replace(checkpoint=state)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_predecessor)
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
        )


async def test_latest_turn_replay_base_reports_missing_scoped_parent() -> None:
    (
        checkpointer,
        thread_id,
        _target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def point_to_missing_parent(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != head_id:
            return checkpoint
        parent_config = deepcopy(checkpoint.parent_config)
        assert parent_config is not None
        parent_config["configurable"]["checkpoint_id"] = "missing-parent"
        return checkpoint._replace(parent_config=parent_config)

    tracking_checkpointer = _CheckpointReadProxy(
        checkpointer,
        point_to_missing_parent,
    )
    history = PdfChatCheckpointHistory(checkpointer=tracking_checkpointer)
    with pytest.raises(
        CanonicalCheckpointError,
        match=rf"^Missing checkpoint missing-parent for thread {thread_id}\.$",
    ):
        await history.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
        )

    assert tracking_checkpointer.get_tuple_checkpoint_ids[-1] == "missing-parent"


async def test_latest_turn_replay_base_rejects_blank_parent_checkpoint_id() -> None:
    (
        checkpointer,
        thread_id,
        _target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def blank_parent_id(checkpoint: CheckpointTuple) -> CheckpointTuple:
        if checkpoint.config["configurable"].get("checkpoint_id") != head_id:
            return checkpoint
        parent_config = deepcopy(checkpoint.parent_config)
        assert parent_config is not None
        parent_config["configurable"]["checkpoint_id"] = "   "
        return checkpoint._replace(parent_config=parent_config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, blank_parent_id)
    )
    with pytest.raises(CanonicalCheckpointError, match="parent id"):
        await history.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
        )


@pytest.mark.parametrize(
    ("corruption", "expected_error"),
    [
        ("thread", r"^Checkpoint parent thread is invalid\.$"),
        ("namespace", r"^Checkpoint parent namespace is invalid\.$"),
        ("configurable-not-mapping", r"^Checkpoint parent config is invalid\.$"),
    ],
)
async def test_latest_turn_replay_base_rejects_parent_config_outside_scope(
    corruption: str,
    expected_error: str,
) -> None:
    (
        checkpointer,
        thread_id,
        _target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def corrupt_parent_scope(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != head_id or checkpoint.parent_config is None:
            return checkpoint
        parent_config = deepcopy(checkpoint.parent_config)
        if corruption == "configurable-not-mapping":
            parent_config["configurable"] = []
            return checkpoint._replace(parent_config=parent_config)
        configurable = parent_config["configurable"]
        if corruption == "thread":
            configurable["thread_id"] = "pdf_chat_agent_v2:wrong-thread"
        else:
            configurable["checkpoint_ns"] = "wrong-namespace"
        return checkpoint._replace(parent_config=parent_config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_parent_scope)
    )
    with pytest.raises(CanonicalCheckpointError, match=expected_error):
        await history.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
        )


async def test_latest_turn_replay_base_rejects_cyclic_parent_ancestry() -> None:
    (
        checkpointer,
        thread_id,
        _target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def make_head_its_own_parent(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != head_id:
            return checkpoint
        return checkpoint._replace(parent_config=deepcopy(checkpoint.config))

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, make_head_its_own_parent)
    )
    with pytest.raises(CanonicalCheckpointError, match="cycle"):
        await history.latest_turn_replay_base(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
        )


async def test_latest_turn_replay_base_follows_branch_parent() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()
    replaced_turn_id = uuid4()
    replacement_turn_id = uuid4()
    first_assistant_id = uuid4()
    replaced_assistant_id = uuid4()
    replacement_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        content="First question",
        assistant_run_id=str(first_assistant_id),
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(replaced_turn_id),
        content="Question to replace",
        assistant_run_id=str(replaced_assistant_id),
    )
    replaced_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=replaced_turn_id,
        assistant_run_id=replaced_assistant_id,
    )
    branch_parent_ref = await history.latest_turn_replay_base(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=replaced_turn_id,
            assistant_id=replaced_assistant_id,
            checkpoint_id=replaced_ref.checkpoint_id,
        ),
    )
    assert branch_parent_ref is not None

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(replacement_turn_id),
        content="Replacement question",
        checkpoint_id=branch_parent_ref.checkpoint_id,
        assistant_run_id=str(replacement_assistant_id),
    )
    replacement_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=replacement_turn_id,
        assistant_run_id=replacement_assistant_id,
    )

    checkpoint_ref = await history.latest_turn_replay_base(
        thread_id=thread_id,
        canonical_final_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=replacement_turn_id,
            assistant_id=replacement_assistant_id,
            checkpoint_id=replacement_ref.checkpoint_id,
        ),
    )

    assert checkpoint_ref == branch_parent_ref
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_ref.checkpoint_id,
    )
    assert [message.content for message in messages] == [
        "First question",
        "Echo: First question",
    ]
