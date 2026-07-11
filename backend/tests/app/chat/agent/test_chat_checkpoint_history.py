from __future__ import annotations

from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.chat.agent.chat_model import EchoChatModel
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import create_pdf_chat_agent
from app.chat.agent.runtime_config import (
    CHAT_TURN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.context.types import PdfChatModelCallContext
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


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
) -> None:
    agent = create_pdf_chat_agent(model=EchoChatModel(), checkpointer=checkpointer)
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


async def test_checkpoint_after_human_turn_returns_step_zero_checkpoint() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = str(uuid4())
    turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=thread_id,
        turn_id=str(turn_id),
        content="Explain this proof",
    )

    checkpoint_id = await history.checkpoint_after_human_turn(
        thread_id=UUID(thread_id),
        turn_id=turn_id,
    )

    assert checkpoint_id is not None
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=thread_id,
        checkpoint_id=checkpoint_id,
    )
    assert [message.content for message in messages] == ["Explain this proof"]
    assert getattr(messages[0], "type", None) == "human"


async def test_checkpoint_before_turn_returns_input_checkpoint_for_first_turn() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="First question",
    )

    checkpoint_id = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=turn_id,
    )

    assert checkpoint_id is not None
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_id,
    )
    assert messages == []


async def test_checkpoint_before_turn_returns_previous_turn_checkpoint_for_second_turn() -> (
    None
):
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        content="First question",
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(second_turn_id),
        content="Second question",
    )

    checkpoint_id = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=second_turn_id,
    )

    assert checkpoint_id is not None
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_id,
    )
    assert [message.content for message in messages] == [
        "First question",
        "Echo: First question",
    ]


async def test_fork_thread_copies_checkpoint_ancestry_and_continues_independently() -> (
    None
):
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(first_turn_id),
        content="First question",
    )
    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(second_turn_id),
        content="Second question",
    )

    checkpoint_id = await history.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        turn_id=second_turn_id,
    )

    assert checkpoint_id is not None
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=checkpoint_id,
    )
    assert [message.content for message in messages] == [
        "First question",
        "Echo: First question",
        "Second question",
        "Echo: Second question",
    ]
    assert isinstance(messages[-1], AIMessage)

    before_second = await history.checkpoint_before_turn(
        thread_id=target_thread_id,
        turn_id=second_turn_id,
    )
    assert before_second is not None
    before_second_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=before_second,
    )
    assert [message.content for message in before_second_messages] == [
        "First question",
        "Echo: First question",
    ]

    third_turn_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(target_thread_id),
        turn_id=str(third_turn_id),
        content="Fork-only question",
    )
    fork_latest = await checkpointer.aget_tuple(
        pdf_chat_agent_config(str(target_thread_id))
    )
    assert fork_latest is not None
    fork_messages = fork_latest.checkpoint["channel_values"]["messages"]
    assert [message.content for message in fork_messages] == [
        "First question",
        "Echo: First question",
        "Second question",
        "Echo: Second question",
        "Fork-only question",
        "Echo: Fork-only question",
    ]

    source_latest = await checkpointer.aget_tuple(
        pdf_chat_agent_config(str(source_thread_id))
    )
    assert source_latest is not None
    source_messages = source_latest.checkpoint["channel_values"]["messages"]
    assert [message.content for message in source_messages] == [
        "First question",
        "Echo: First question",
        "Second question",
        "Echo: Second question",
    ]


async def test_checkpoint_before_turn_follows_branch_parent() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    first_turn_id = uuid4()
    replaced_turn_id = uuid4()
    replacement_turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(first_turn_id),
        content="First question",
    )
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(replaced_turn_id),
        content="Question to replace",
    )
    branch_parent_id = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=replaced_turn_id,
    )
    assert branch_parent_id is not None

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(replacement_turn_id),
        content="Replacement question",
        checkpoint_id=branch_parent_id,
    )

    checkpoint_id = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=replacement_turn_id,
    )

    assert checkpoint_id == branch_parent_id
    messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(thread_id),
        checkpoint_id=checkpoint_id,
    )
    assert [message.content for message in messages] == [
        "First question",
        "Echo: First question",
    ]


async def test_checkpoint_lookup_uses_turn_metadata_not_message_id() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Message ids should not matter",
        message_id="langgraph-message-id-not-db-id",
    )

    checkpoint_id = await history.checkpoint_after_human_turn(
        thread_id=thread_id,
        turn_id=turn_id,
    )

    assert checkpoint_id is not None


async def test_checkpoint_lookup_returns_none_without_turn_metadata() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()

    agent = create_pdf_chat_agent(model=EchoChatModel(), checkpointer=checkpointer)
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Legacy question", id=str(uuid4()))]},
        config=pdf_chat_agent_config(str(thread_id)),
        context=_chat_context(),
    )

    assert (
        await history.checkpoint_after_human_turn(
            thread_id=thread_id,
            turn_id=uuid4(),
        )
        is None
    )
    assert (
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=uuid4(),
        )
        is None
    )


async def test_checkpoint_history_reads_only_current_namespaced_thread_state() -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()

    agent = create_pdf_chat_agent(model=EchoChatModel(), checkpointer=checkpointer)
    await agent.ainvoke(
        {"messages": [HumanMessage(content="Unnamespaced question", id=str(uuid4()))]},
        config={
            "configurable": {"thread_id": str(thread_id)},
            "metadata": {CHAT_TURN_ID_METADATA_KEY: str(turn_id)},
        },
        context=_chat_context(),
    )

    assert (
        await history.checkpoint_after_human_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        is None
    )
    assert (
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        is None
    )
