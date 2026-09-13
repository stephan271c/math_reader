from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import PdfChatAgent
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextState,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.enums import ChatMessageRole


from tests.app.chat.agent.checkpoint_test_support import (
    _assistant_row,
    _run_turn,
    create_test_checkpoint_history,
)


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


async def test_completed_assistant_lookup_supplies_exact_metadata_filter(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    selected_turn_id = uuid4()
    selected_assistant_id = uuid4()
    newer_turn_id = uuid4()
    newer_assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=str(thread_id),
        turn_id=str(selected_turn_id),
        content="Selected answer",
        assistant_run_id=str(selected_assistant_id),
    )
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=str(thread_id),
        turn_id=str(newer_turn_id),
        content="Newer unrelated answer",
        assistant_run_id=str(newer_assistant_id),
    )
    list_checkpoints = MagicMock(wraps=checkpointer.alist)
    monkeypatch.setattr(checkpointer, "alist", list_checkpoints)

    ref = await create_test_checkpoint_history(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=selected_turn_id,
        assistant_run_id=selected_assistant_id,
    )

    assert ref.turn_id == selected_turn_id
    assert ref.producer_assistant_run_id == selected_assistant_id
    assert [call.kwargs["filter"] for call in list_checkpoints.call_args_list] == [
        {
            CHAT_TURN_ID_METADATA_KEY: str(selected_turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(selected_assistant_id),
        }
    ]


async def test_canonical_head_rejects_missing_referenced_checkpoint() -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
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


async def test_checkpoint_context_distinguishes_pre_sidecar_from_present_facts() -> (
    None
):
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    ref = CanonicalCheckpointRef(
        checkpoint_id="retained-context-head",
        turn_id=turn_id,
        producer_assistant_run_id=assistant_id,
    )
    human = HumanMessage(content="Retained turn", id=str(uuid4()))
    snapshot = StateSnapshot(
        values={
            "messages": [
                human,
                AIMessage(content="Retained answer", id=str(assistant_id)),
            ]
        },
        next=(),
        config=pdf_chat_agent_config(str(thread_id), checkpoint_id=ref.checkpoint_id),
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
        created_at="2026-09-12T00:00:00+00:00",
        parent_config=None,
        tasks=(),
        interrupts=(),
    )
    agent = AsyncMock(spec=PdfChatAgent)
    agent.aget_state.return_value = snapshot
    history = PdfChatCheckpointHistory(
        agent=agent, checkpointer=create_memory_checkpointer()
    )

    pre_sidecar = await history.context_facts_for_checkpoint(
        thread_id=thread_id,
        ref=ref,
    )

    assert pre_sidecar.state is CheckpointContextState.PRE_SIDECAR
    assert pre_sidecar.facts is None

    facts = CheckpointContextFacts(
        initial_current_pdf=CurrentPdfContext(),
        initial_document_snapshots=(),
        latest_document_snapshots=(),
        latest_reading_position=None,
    )
    with_sidecar = human.model_copy(deep=True)
    with_sidecar.response_metadata[CHECKPOINT_CONTEXT_FACTS_KEY] = facts.to_metadata()
    agent.aget_state.return_value = snapshot._replace(
        values={"messages": [with_sidecar, snapshot.values["messages"][-1]]}
    )

    present = await history.context_facts_for_checkpoint(thread_id=thread_id, ref=ref)

    assert present.state is CheckpointContextState.PRESENT
    assert present.facts == facts
    assert all(
        call.args[0]["configurable"]["checkpoint_id"] == ref.checkpoint_id
        for call in agent.aget_state.call_args_list
    )


async def test_canonical_head_rejects_absent_reference_metadata() -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.metadata_json = {}

    with pytest.raises(CanonicalCheckpointError, match="reference is missing"):
        await create_test_checkpoint_history(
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
        "checkpoint_id": 7,
    }

    with pytest.raises(CanonicalCheckpointError, match="metadata is undecodable"):
        await create_test_checkpoint_history(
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
        await create_test_checkpoint_history(
            checkpointer=create_memory_checkpointer()
        ).resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=assistant,
        )


async def test_canonical_head_rejects_producer_owned_by_another_assistant(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    producer_id = uuid4()
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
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

    with pytest.raises(CanonicalCheckpointError, match="producer is invalid"):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=uuid4(),
                checkpoint_id=ref.checkpoint_id,
            ),
        )


async def test_canonical_assistant_pointer_retains_persisted_branch(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    canonical_assistant_id = uuid4()
    unpersisted_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        session_factory=session_factory,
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
        session_factory=session_factory,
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
    selected_messages = await history.messages_for_checkpoint(
        thread_id=thread_id, ref=canonical_ref
    )
    assert [message.content for message in selected_messages] == [
        "Canonical answer",
        "Echo: Canonical answer",
    ]


async def test_canonical_head_rejects_sql_owner_from_another_thread() -> None:
    history = create_test_checkpoint_history(checkpointer=create_memory_checkpointer())
    assistant = _assistant_row(
        thread_id=uuid4(),
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )

    with pytest.raises(CanonicalCheckpointError, match="another thread"):
        await history.resolve_canonical_head(
            thread_id=uuid4(), assistant_message=assistant
        )


async def test_selected_checkpoint_cannot_be_read_from_another_thread(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Owned answer",
        assistant_run_id=str(assistant_id),
    )
    ref = await history.canonical_ref_for_completed_assistant(
        thread_id=thread_id, turn_id=turn_id, assistant_run_id=assistant_id
    )

    with pytest.raises(CanonicalCheckpointError):
        await history.state_for_checkpoint(thread_id=uuid4(), ref=ref)

    assert (await history.messages_for_checkpoint(thread_id=thread_id, ref=ref))[
        -1
    ].content == "Echo: Owned answer"


@pytest.mark.parametrize(
    ("config_key", "incorrect_value"),
    [
        ("thread_id", f"{PDF_CHAT_CHECKPOINT_NS}:{UUID(int=1)}"),
        ("checkpoint_ns", "another-namespace"),
        ("checkpoint_id", "unselected-checkpoint"),
    ],
)
async def test_selected_checkpoint_rejects_mismatched_native_state_identity(
    config_key: str, incorrect_value: str
) -> None:
    thread_id = uuid4()
    ref = CanonicalCheckpointRef(
        checkpoint_id="accepted-checkpoint",
        turn_id=uuid4(),
        producer_assistant_run_id=uuid4(),
    )
    config = pdf_chat_agent_config(str(thread_id), checkpoint_id=ref.checkpoint_id)
    config["configurable"][config_key] = incorrect_value
    snapshot = StateSnapshot(
        values={
            "messages": [
                AIMessage(
                    content="Answer from the wrong state",
                    id=str(ref.producer_assistant_run_id),
                )
            ]
        },
        next=(),
        config=config,
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(ref.turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(ref.producer_assistant_run_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
        created_at="2026-09-12T00:00:00+00:00",
        parent_config=None,
        tasks=(),
        interrupts=(),
    )
    agent = AsyncMock(spec=PdfChatAgent)
    agent.aget_state.return_value = snapshot
    history = PdfChatCheckpointHistory(
        agent=agent, checkpointer=create_memory_checkpointer()
    )

    with pytest.raises(CanonicalCheckpointError):
        await history.state_for_checkpoint(thread_id=thread_id, ref=ref)

    agent.aget_state.assert_awaited_once_with(
        pdf_chat_agent_config(str(thread_id), checkpoint_id=ref.checkpoint_id)
    )
