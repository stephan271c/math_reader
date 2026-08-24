from __future__ import annotations

from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import CheckpointTuple

from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
)
from app.chat.context.checkpoint_context import (
    CHECKPOINT_CONTEXT_FACTS_KEY,
    CheckpointContextFacts,
    CheckpointContextState,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.enums import ChatMessageRole


from tests.app.chat.agent.checkpoint_test_support import (
    _CheckpointReadProxy,
    _assistant_row,
    _run_turn,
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


async def test_checkpoint_context_distinguishes_pre_sidecar_from_present_facts() -> (
    None
):
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    checkpoint_id = "retained-context-head"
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
                    HumanMessage(content="Retained turn", id=str(uuid4())),
                    AIMessage(content="Retained answer", id=str(assistant_id)),
                ]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
    )

    class _Checkpointer:
        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    checkpointer = _Checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)  # type: ignore[arg-type]
    ref = CanonicalCheckpointRef(
        checkpoint_id=checkpoint_id,
        turn_id=turn_id,
        producer_assistant_run_id=assistant_id,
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

    def add_context_sidecar(checkpoint: CheckpointTuple) -> CheckpointTuple:
        state = deepcopy(checkpoint.checkpoint)
        messages = state["channel_values"]["messages"]
        human = next(
            message for message in messages if isinstance(message, HumanMessage)
        )
        human.response_metadata[CHECKPOINT_CONTEXT_FACTS_KEY] = facts.to_metadata()
        return checkpoint._replace(checkpoint=state)

    present = await PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, add_context_sidecar)
    ).context_facts_for_checkpoint(thread_id=thread_id, ref=ref)

    assert present.state is CheckpointContextState.PRESENT
    assert present.facts == facts


async def test_canonical_head_rejects_absent_reference_metadata() -> None:
    thread_id = uuid4()
    assistant = _assistant_row(
        thread_id=thread_id,
        turn_id=uuid4(),
        assistant_id=uuid4(),
        checkpoint_id="unused",
    )
    assistant.metadata_json = {"message_schema_version": 4}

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
        "message_schema_version": 4,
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
