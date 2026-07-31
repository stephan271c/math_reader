from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from tests.app.chat_agent_helpers import (
    EchoChatModel,
    ScriptedToolChatModel,
    _pdf_chat_model_call_context,
    create_test_pdf_chat_agent,
)


class _CheckpointReadProxy:
    def __init__(
        self,
        delegate: BaseCheckpointSaver,
        transform: Callable[[CheckpointTuple], CheckpointTuple],
    ) -> None:
        self.delegate = delegate
        self.transform = transform
        self.get_tuple_checkpoint_ids: list[str | None] = []
        self.list_calls = 0
        self.list_filters: list[object] = []

    async def aget_tuple(self, config) -> CheckpointTuple | None:
        self.get_tuple_checkpoint_ids.append(
            config.get("configurable", {}).get("checkpoint_id")
        )
        checkpoint = await self.delegate.aget_tuple(config)
        return None if checkpoint is None else self.transform(checkpoint)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        self.list_calls += 1
        self.list_filters.append(filter)
        async for checkpoint in self.delegate.alist(
            config,
            filter=filter,
            before=before,
            limit=limit,
        ):
            yield self.transform(checkpoint)

    async def aput(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "checkpoint-history read fake received an unexpected write"
        )

    async def aput_writes(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("checkpoint-history read fake received unexpected writes")

    async def adelete_thread(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "checkpoint-history read fake received an unexpected delete"
        )


class _ApplicationIdentityEchoChatModel(EchoChatModel):
    assistant_message_id: str

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )
        result.generations[0].message.id = self.assistant_message_id
        return result


@tool
def checkpoint_lookup(query: str) -> str:
    """Return deterministic data for checkpoint-history tests."""

    return f"Checkpoint lookup result for {query}."


class _CheckpointToolMiddleware(AgentMiddleware):
    tools = [checkpoint_lookup]


def _chat_context() -> PdfChatModelCallContext:
    return _pdf_chat_model_call_context(
        project_id=str(uuid4()),
        observability_request_id="req_checkpoint_history_test",
    )


async def _run_turn(
    checkpointer: BaseCheckpointSaver,
    *,
    thread_id: str,
    turn_id: str,
    content: str,
    message_id: str | None = None,
    checkpoint_id: str | None = None,
    assistant_run_id: str | None = None,
) -> None:
    model = (
        _ApplicationIdentityEchoChatModel(assistant_message_id=assistant_run_id)
        if assistant_run_id is not None
        else EchoChatModel()
    )
    agent = create_test_pdf_chat_agent(model=model, checkpointer=checkpointer)
    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=content,
                    id=message_id or str(uuid4()),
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


async def _checkpoint_messages(
    checkpointer: BaseCheckpointSaver,
    *,
    thread_id: str,
    checkpoint_id: str,
) -> list[BaseMessage]:
    checkpoint = await checkpointer.aget_tuple(
        pdf_chat_agent_config(thread_id, checkpoint_id=checkpoint_id)
    )
    assert checkpoint is not None
    messages = checkpoint.checkpoint["channel_values"].get("messages", [])
    assert isinstance(messages, list)
    return [message for message in messages if isinstance(message, BaseMessage)]


async def _checkpoint_parent_id(
    checkpointer: BaseCheckpointSaver,
    *,
    thread_id: UUID,
    checkpoint_id: str,
) -> str:
    checkpoint = await checkpointer.aget_tuple(
        pdf_chat_agent_config(str(thread_id), checkpoint_id=checkpoint_id)
    )
    assert checkpoint is not None
    parent_config = checkpoint.parent_config
    assert parent_config is not None
    parent_id = parent_config.get("configurable", {}).get("checkpoint_id")
    assert isinstance(parent_id, str)
    return parent_id


def _pending_application_messages(checkpoint: CheckpointTuple) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for _task_id, channel, value in checkpoint.pending_writes or ():
        if channel != "messages" or not isinstance(value, list):
            continue
        messages.extend(item for item in value if isinstance(item, BaseMessage))
    return messages


def _assistant_row(
    *,
    thread_id: UUID,
    turn_id: UUID,
    assistant_id: UUID,
    checkpoint_id: str,
    producer_id: UUID | None = None,
) -> ChatMessage:
    return ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="answer",
        turn_id=turn_id,
        metadata_json={
            "message_schema_version": 2,
            "canonical_checkpoint": {
                "checkpoint_id": checkpoint_id,
                "turn_id": str(turn_id),
                "producer_assistant_run_id": str(producer_id or assistant_id),
            },
        },
    )


def _append_invalid_message_tail(checkpoint: CheckpointTuple) -> CheckpointTuple:
    state = deepcopy(checkpoint.checkpoint)
    messages = state.get("channel_values", {}).get("messages")
    if not isinstance(messages, list):
        return checkpoint
    messages.append({"invalid": "tail"})
    return checkpoint._replace(checkpoint=state)


@pytest.mark.parametrize(
    ("checkpoint_id", "turn_id", "producer_id", "error_type"),
    [
        ("", uuid4(), uuid4(), ValueError),
        ("   ", uuid4(), uuid4(), ValueError),
        (UUID(int=1), uuid4(), uuid4(), ValueError),
        ("checkpoint", "not-a-uuid", uuid4(), ValueError),
        ("checkpoint", uuid4(), "not-a-uuid", ValueError),
    ],
)
def test_canonical_checkpoint_ref_enforces_runtime_types(
    checkpoint_id: object,
    turn_id: object,
    producer_id: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        CanonicalCheckpointRef(  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            turn_id=turn_id,
            producer_assistant_run_id=producer_id,
        )


async def test_completed_assistant_lookup_supplies_exact_metadata_filter() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    selected_turn_id = uuid4()
    selected_assistant_id = uuid4()
    newer_turn_id = uuid4()
    newer_assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(selected_turn_id),
        content="Selected answer",
        assistant_run_id=str(selected_assistant_id),
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(newer_turn_id),
        content="Newer unrelated answer",
        assistant_run_id=str(newer_assistant_id),
    )
    proxy = _CheckpointReadProxy(checkpointer, lambda item: item)

    ref = await PdfChatCheckpointHistory(
        checkpointer=proxy
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=selected_turn_id,
        assistant_run_id=selected_assistant_id,
    )

    assert ref.turn_id == selected_turn_id
    assert ref.producer_assistant_run_id == selected_assistant_id
    assert proxy.list_filters == [
        {
            CHAT_TURN_ID_METADATA_KEY: str(selected_turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(selected_assistant_id),
        }
    ]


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


async def test_canonical_head_rejects_missing_referenced_checkpoint() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()

    with pytest.raises(CanonicalCheckpointError):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=first_turn_id,
                assistant_id=uuid4(),
                checkpoint_id="missing-reference",
            ),
        )


async def test_canonical_head_rejects_absent_reference_metadata() -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.metadata_json = {"message_schema_version": 2}

    with pytest.raises(CanonicalCheckpointError, match="reference is missing"):
        await PdfChatCheckpointHistory(
            checkpointer=create_memory_checkpointer()
        ).resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )


async def test_canonical_head_rejects_malformed_reference_metadata() -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.metadata_json = {
        "message_schema_version": 2,
        "canonical_checkpoint": "not-a-reference",
    }

    with pytest.raises(CanonicalCheckpointError, match="metadata is undecodable"):
        await PdfChatCheckpointHistory(
            checkpointer=create_memory_checkpointer()
        ).resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )


@pytest.mark.parametrize(
    "field",
    ["checkpoint_id", "turn_id", "producer_assistant_run_id"],
)
async def test_canonical_head_rejects_blank_serialized_reference_values(
    field: str,
) -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.metadata_json["canonical_checkpoint"][field] = "   "

    with pytest.raises(CanonicalCheckpointError):
        await PdfChatCheckpointHistory(
            checkpointer=create_memory_checkpointer()
        ).resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )


async def test_canonical_head_rejects_non_assistant_owner() -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.role = ChatMessageRole.human

    with pytest.raises(CanonicalCheckpointError, match="not an assistant"):
        await PdfChatCheckpointHistory(
            checkpointer=create_memory_checkpointer()
        ).resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )


async def test_canonical_head_rejects_producer_owned_by_another_assistant() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    producer_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Canonical answer",
        assistant_run_id=str(producer_id),
    )
    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=producer_id,
    )

    with pytest.raises(CanonicalCheckpointError, match="does not match its assistant"):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=uuid4(),
                checkpoint_id=ref.checkpoint_id,
                producer_id=producer_id,
            ),
        )


async def test_canonical_assistant_pointer_rejects_newer_unpersisted_branch() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    canonical_assistant_id = uuid4()
    unpersisted_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Canonical answer",
        assistant_run_id=str(canonical_assistant_id),
    )
    canonical_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=canonical_assistant_id,
    )

    # LangGraph completed a newer branch, but its assistant was never committed
    # to the transcript. Canonical regeneration retains the DB-persisted pointer.
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Unpersisted regeneration",
        assistant_run_id=str(unpersisted_assistant_id),
    )

    assert (
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=canonical_assistant_id,
                checkpoint_id=canonical_ref.checkpoint_id,
            ),
        )
        == canonical_ref
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=canonical_assistant_id,
                checkpoint_id=canonical_ref.checkpoint_id,
                producer_id=unpersisted_assistant_id,
            ),
        )

    mismatched_turn_assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_id=canonical_assistant_id,
        checkpoint_id=canonical_ref.checkpoint_id,
    )
    mismatched_turn_assistant.metadata_json["canonical_checkpoint"]["turn_id"] = str(
        uuid4()
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=mismatched_turn_assistant,
        )


async def test_checkpoint_discovery_rejects_non_message_after_ai_tail() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Invalid tail",
        assistant_run_id=str(assistant_id),
    )

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(
            checkpointer,
            _append_invalid_message_tail,
        )
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.canonical_ref_for_completed_assistant(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_run_id=assistant_id,
        )


_CHECKPOINT_CONFIG_CORRUPTIONS: dict[str, tuple[str, object]] = {
    "configured-thread": ("thread_id", "pdf_chat_agent_v2:wrong-thread"),
    "configured-namespace": ("checkpoint_ns", "wrong-namespace"),
    "configured-checkpoint-id-type": ("checkpoint_id", UUID(int=1)),
    "configured-checkpoint-id-blank": ("checkpoint_id", "   "),
}

_CHECKPOINT_METADATA_CORRUPTIONS: dict[str, tuple[str, object]] = {
    "metadata-thread": (CHAT_THREAD_ID_METADATA_KEY, "wrong-thread"),
    "metadata-namespace": (PDF_CHAT_CHECKPOINT_NS_METADATA_KEY, "wrong-namespace"),
    "metadata-turn-type": (CHAT_TURN_ID_METADATA_KEY, UUID(int=2)),
    "metadata-turn-malformed": (CHAT_TURN_ID_METADATA_KEY, "not-a-turn-uuid"),
    "metadata-assistant-type": (CHAT_ASSISTANT_RUN_ID_METADATA_KEY, UUID(int=3)),
    "metadata-assistant-malformed": (
        CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
        "not-an-assistant-uuid",
    ),
}

_CANONICAL_BRANCH_CORRUPTION_FACTS = (
    *_CHECKPOINT_CONFIG_CORRUPTIONS,
    "configured-namespace-missing",
    *_CHECKPOINT_METADATA_CORRUPTIONS,
    "metadata-not-mapping",
    "channel-values-missing",
    "channel-values-not-mapping",
    "messages-missing",
    "messages-empty",
    "messages-not-list",
    "messages-non-ai-head",
    "messages-invalid-tail",
)


def _corrupt_canonical_branch(
    checkpoint: CheckpointTuple,
    fact: str,
) -> CheckpointTuple:
    if fact in _CHECKPOINT_CONFIG_CORRUPTIONS:
        key, value = _CHECKPOINT_CONFIG_CORRUPTIONS[fact]
        config = deepcopy(checkpoint.config)
        config["configurable"][key] = value
        return checkpoint._replace(config=config)
    if fact == "configured-namespace-missing":
        config = deepcopy(checkpoint.config)
        config["configurable"].pop("checkpoint_ns")
        return checkpoint._replace(config=config)
    if fact in _CHECKPOINT_METADATA_CORRUPTIONS:
        key, value = _CHECKPOINT_METADATA_CORRUPTIONS[fact]
        metadata = deepcopy(checkpoint.metadata)
        metadata[key] = value
        return checkpoint._replace(metadata=metadata)
    if fact == "metadata-not-mapping":
        return checkpoint._replace(metadata=[])

    state = deepcopy(checkpoint.checkpoint)
    if fact == "channel-values-missing":
        state.pop("channel_values")
    elif fact == "channel-values-not-mapping":
        state["channel_values"] = []
    elif fact == "messages-missing":
        state["channel_values"].pop("messages")
    elif fact == "messages-empty":
        state["channel_values"]["messages"] = []
    elif fact == "messages-not-list":
        state["channel_values"]["messages"] = AIMessage(content="bare")
    elif fact == "messages-non-ai-head":
        state["channel_values"]["messages"][-1] = HumanMessage(content="not AI")
    elif fact == "messages-invalid-tail":
        state["channel_values"]["messages"].append({"invalid": "tail"})
    else:  # pragma: no cover - the declarative table owns the closed fact set
        raise AssertionError(f"unhandled checkpoint corruption fact: {fact}")
    return checkpoint._replace(checkpoint=state)


@pytest.mark.parametrize("fact", _CANONICAL_BRANCH_CORRUPTION_FACTS)
async def test_canonical_head_rejects_declarative_branch_corruption(
    fact: str,
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Canonical branch",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )
    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(
            checkpointer,
            lambda checkpoint: _corrupt_canonical_branch(checkpoint, fact),
        )
    )

    with pytest.raises(CanonicalCheckpointError):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=assistant_id,
                checkpoint_id=ref.checkpoint_id,
            ),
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


async def test_fork_remaps_application_messages_and_head_identity() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    forker = PdfChatCheckpointForker(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    turn_id = uuid4()
    source_human_id = uuid4()
    source_assistant_id = uuid4()
    target_human_id = uuid4()
    target_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(turn_id),
        content="Question",
        message_id=str(source_human_id),
        assistant_run_id=str(source_assistant_id),
    )
    source_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=turn_id,
        assistant_run_id=source_assistant_id,
    )

    copied_ref = await forker.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        canonical_ref=source_ref,
        message_id_map={
            source_human_id: target_human_id,
            source_assistant_id: target_assistant_id,
        },
    )

    copied_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=copied_ref.checkpoint_id,
    )
    assert [(type(message), message.id) for message in copied_messages] == [
        (HumanMessage, str(target_human_id)),
        (AIMessage, str(target_assistant_id)),
    ]
    copied_head = await checkpointer.aget_tuple(
        pdf_chat_agent_config(
            str(target_thread_id), checkpoint_id=copied_ref.checkpoint_id
        )
    )
    assert copied_head is not None
    assert {
        key: copied_head.metadata[key]
        for key in (
            CHAT_THREAD_ID_METADATA_KEY,
            CHAT_TURN_ID_METADATA_KEY,
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
        )
    } == {
        CHAT_THREAD_ID_METADATA_KEY: str(target_thread_id),
        CHAT_TURN_ID_METADATA_KEY: str(turn_id),
        CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(target_assistant_id),
    }


async def test_fork_remaps_pending_application_message_ids() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    forker = PdfChatCheckpointForker(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    turn_id = uuid4()
    source_human_id = uuid4()
    source_assistant_id = uuid4()
    target_human_id = uuid4()
    target_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(turn_id),
        content="Question",
        message_id=str(source_human_id),
        assistant_run_id=str(source_assistant_id),
    )
    source_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=turn_id,
        assistant_run_id=source_assistant_id,
    )
    await checkpointer.aput_writes(
        pdf_chat_agent_config(
            str(source_thread_id), checkpoint_id=source_ref.checkpoint_id
        ),
        [
            (
                "messages",
                [
                    HumanMessage(content="pending human", id=str(source_human_id)),
                    AIMessage(
                        content="pending assistant",
                        id=str(source_assistant_id),
                    ),
                ],
            )
        ],
        "pending-task",
    )

    copied_ref = await forker.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        canonical_ref=source_ref,
        message_id_map={
            source_human_id: target_human_id,
            source_assistant_id: target_assistant_id,
        },
    )

    copied_head = await checkpointer.aget_tuple(
        pdf_chat_agent_config(
            str(target_thread_id), checkpoint_id=copied_ref.checkpoint_id
        )
    )
    assert copied_head is not None
    assert [
        (type(message), message.id)
        for message in _pending_application_messages(copied_head)
    ] == [
        (HumanMessage, str(target_human_id)),
        (AIMessage, str(target_assistant_id)),
    ]


async def test_fork_preserves_source_application_facts() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    forker = PdfChatCheckpointForker(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    turn_id = uuid4()
    source_human_id = uuid4()
    source_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(turn_id),
        content="Source question",
        message_id=str(source_human_id),
        assistant_run_id=str(source_assistant_id),
    )
    source_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=turn_id,
        assistant_run_id=source_assistant_id,
    )
    source_config = pdf_chat_agent_config(
        str(source_thread_id), checkpoint_id=source_ref.checkpoint_id
    )
    await checkpointer.aput_writes(
        source_config,
        [
            (
                "messages",
                [
                    HumanMessage(content="pending human", id=str(source_human_id)),
                    AIMessage(
                        content="pending assistant",
                        id=str(source_assistant_id),
                    ),
                ],
            )
        ],
        "pending-task",
    )
    source_before = await checkpointer.aget_tuple(source_config)
    assert source_before is not None
    source_messages_before = [
        (message.id, message.content)
        for message in await _checkpoint_messages(
            checkpointer,
            thread_id=str(source_thread_id),
            checkpoint_id=source_ref.checkpoint_id,
        )
    ]
    source_pending_before = [
        (message.id, message.content)
        for message in _pending_application_messages(source_before)
    ]
    source_identity_before = {
        key: source_before.metadata[key]
        for key in (
            CHAT_THREAD_ID_METADATA_KEY,
            CHAT_TURN_ID_METADATA_KEY,
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
        )
    }
    assert source_messages_before == [
        (str(source_human_id), "Source question"),
        (str(source_assistant_id), "Echo: Source question"),
    ]
    assert source_pending_before == [
        (str(source_human_id), "pending human"),
        (str(source_assistant_id), "pending assistant"),
    ]
    assert source_identity_before == {
        CHAT_THREAD_ID_METADATA_KEY: str(source_thread_id),
        CHAT_TURN_ID_METADATA_KEY: str(turn_id),
        CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(source_assistant_id),
    }

    await forker.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        canonical_ref=source_ref,
        message_id_map={
            source_human_id: uuid4(),
            source_assistant_id: uuid4(),
        },
    )

    source_after = await checkpointer.aget_tuple(source_config)
    assert source_after is not None
    assert [
        (message.id, message.content)
        for message in await _checkpoint_messages(
            checkpointer,
            thread_id=str(source_thread_id),
            checkpoint_id=source_ref.checkpoint_id,
        )
    ] == source_messages_before
    assert [
        (message.id, message.content)
        for message in _pending_application_messages(source_after)
    ] == source_pending_before
    assert {
        key: source_after.metadata[key]
        for key in (
            CHAT_THREAD_ID_METADATA_KEY,
            CHAT_TURN_ID_METADATA_KEY,
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
        )
    } == source_identity_before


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
