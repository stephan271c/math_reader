from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import CheckpointTuple
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import CanonicalCheckpointError
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)


from tests.app.chat.agent.checkpoint_test_support import (
    _checkpoint_messages,
    _run_turn,
)


def _pending_application_messages(checkpoint: CheckpointTuple) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for _task_id, channel, value in checkpoint.pending_writes or ():
        if channel != "messages" or not isinstance(value, list):
            continue
        messages.extend(item for item in value if isinstance(item, BaseMessage))
    return messages


async def test_fork_remaps_application_messages_and_head_identity(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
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
        session_factory=session_factory,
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


async def test_fork_remaps_pending_application_message_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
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
        session_factory=session_factory,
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


async def test_fork_preserves_source_application_facts(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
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
        session_factory=session_factory,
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


async def test_fork_rejects_checkpoint_id_changed_during_storage(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    source_human_id = uuid4()
    source_assistant_id = uuid4()
    target_human_id = uuid4()
    target_assistant_id = uuid4()
    turn_id = uuid4()
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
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
    real_aput = checkpointer.aput

    async def return_changed_checkpoint_id(*args, **kwargs):
        stored_config = await real_aput(*args, **kwargs)
        changed_config = deepcopy(stored_config)
        changed_config["configurable"]["checkpoint_id"] = "changed-on-store"
        return changed_config

    monkeypatch.setattr(checkpointer, "aput", return_changed_checkpoint_id)

    with pytest.raises(CanonicalCheckpointError, match="identity changed"):
        await PdfChatCheckpointForker(
            checkpointer=checkpointer
        ).fork_thread_at_assistant_turn(
            source_thread_id=source_thread_id,
            target_thread_id=target_thread_id,
            canonical_ref=source_ref,
            message_id_map={
                source_human_id: target_human_id,
                source_assistant_id: target_assistant_id,
            },
        )
