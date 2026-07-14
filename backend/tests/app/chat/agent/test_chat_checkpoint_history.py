from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatResult
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from app.chat.agent.chat_model import EchoChatModel
from app.chat.agent.checkpoint_history import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
    PdfChatCheckpointHistory,
)
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import create_pdf_chat_agent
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
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


class _CheckpointReadProxy:
    def __init__(
        self,
        delegate: BaseCheckpointSaver,
        transform: Callable[[CheckpointTuple], CheckpointTuple],
    ) -> None:
        self.delegate = delegate
        self.transform = transform

    async def aget_tuple(self, config) -> CheckpointTuple | None:
        checkpoint = await self.delegate.aget_tuple(config)
        return None if checkpoint is None else self.transform(checkpoint)

    async def alist(self, config):
        async for checkpoint in self.delegate.alist(config):
            yield self.transform(checkpoint)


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
    agent = create_pdf_chat_agent(model=model, checkpointer=checkpointer)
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
            "canonical_checkpoint": {
                "checkpoint_id": checkpoint_id,
                "turn_id": str(turn_id),
                "producer_assistant_run_id": str(producer_id or assistant_id),
            }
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
        ("checkpoint", "not-a-uuid", uuid4(), TypeError),
        ("checkpoint", uuid4(), "not-a-uuid", TypeError),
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


async def test_checkpoint_before_turn_returns_input_checkpoint_for_first_turn() -> None:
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

    checkpoint_ref = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=turn_id,
        canonical_assistant=_assistant_row(
            thread_id=thread_id,
            turn_id=turn_id,
            assistant_id=assistant_id,
            checkpoint_id=ref.checkpoint_id,
        ),
    )

    assert checkpoint_ref is None


async def test_checkpoint_before_turn_returns_previous_turn_checkpoint_for_second_turn() -> (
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

    checkpoint_ref = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=second_turn_id,
        canonical_assistant=_assistant_row(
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
    assistant.metadata_json = {}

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
    assistant.metadata_json = {"canonical_checkpoint": "not-a-reference"}

    with pytest.raises(CanonicalCheckpointError, match="reference is missing"):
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


@pytest.mark.parametrize(
    "configurable_update",
    [
        {"thread_id": "pdf_chat_agent_v2:wrong-thread"},
        {"checkpoint_ns": "wrong-namespace"},
        {"checkpoint_ns": None},
    ],
)
async def test_canonical_head_rejects_invalid_configured_scope(
    configurable_update: dict[str, object],
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Scoped answer",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def corrupt_scope(checkpoint: CheckpointTuple) -> CheckpointTuple:
        config = deepcopy(checkpoint.config)
        if configurable_update == {"checkpoint_ns": None}:
            config["configurable"].pop("checkpoint_ns")
        else:
            config["configurable"].update(configurable_update)
        return checkpoint._replace(config=config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_scope)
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


@pytest.mark.parametrize("invalid_checkpoint_id", [UUID(int=1), "   "])
async def test_canonical_head_rejects_invalid_configured_checkpoint_id(
    invalid_checkpoint_id: object,
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Malformed checkpoint id",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def corrupt_checkpoint_id(checkpoint: CheckpointTuple) -> CheckpointTuple:
        config = deepcopy(checkpoint.config)
        config["configurable"]["checkpoint_id"] = invalid_checkpoint_id
        return checkpoint._replace(config=config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_checkpoint_id)
    )
    with pytest.raises(CanonicalCheckpointError, match="id"):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=assistant_id,
                checkpoint_id=ref.checkpoint_id,
            ),
        )


@pytest.mark.parametrize(
    ("metadata_key", "invalid_value"),
    [
        (CHAT_THREAD_ID_METADATA_KEY, "wrong-thread"),
        (PDF_CHAT_CHECKPOINT_NS_METADATA_KEY, "wrong-namespace"),
    ],
)
async def test_canonical_head_rejects_invalid_application_metadata_scope(
    metadata_key: str,
    invalid_value: str,
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Application-scoped answer",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def corrupt_metadata(checkpoint: CheckpointTuple) -> CheckpointTuple:
        metadata = deepcopy(checkpoint.metadata)
        metadata[metadata_key] = invalid_value
        return checkpoint._replace(metadata=metadata)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_metadata)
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


@pytest.mark.parametrize(
    "metadata_key",
    [CHAT_TURN_ID_METADATA_KEY, CHAT_ASSISTANT_RUN_ID_METADATA_KEY],
)
async def test_canonical_head_rejects_non_string_application_identity_metadata(
    metadata_key: str,
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Malformed application identity",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def corrupt_metadata(checkpoint: CheckpointTuple) -> CheckpointTuple:
        metadata = deepcopy(checkpoint.metadata)
        metadata[metadata_key] = (
            turn_id if metadata_key == CHAT_TURN_ID_METADATA_KEY else assistant_id
        )
        return checkpoint._replace(metadata=metadata)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_metadata)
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


async def test_canonical_head_rejects_non_ai_checkpoint() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Expected AI head",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def replace_ai(checkpoint: CheckpointTuple) -> CheckpointTuple:
        state = deepcopy(checkpoint.checkpoint)
        state["channel_values"]["messages"][-1] = HumanMessage(content="not AI")
        return checkpoint._replace(checkpoint=state)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, replace_ai)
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


@pytest.mark.parametrize(
    "corruption",
    [
        "metadata",
        "channel_values_missing",
        "channel_values_non_mapping",
        "messages_missing",
        "messages_empty",
        "messages_bare_ai",
        "messages_non_list",
    ],
)
async def test_canonical_head_normalizes_corrupt_checkpoint_shapes(
    corruption: str,
) -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Corrupt shape",
        assistant_run_id=str(assistant_id),
    )
    ref = await PdfChatCheckpointHistory(
        checkpointer=checkpointer
    ).canonical_ref_for_completed_assistant(
        thread_id=thread_id,
        turn_id=turn_id,
        assistant_run_id=assistant_id,
    )

    def corrupt_shape(checkpoint: CheckpointTuple) -> CheckpointTuple:
        if corruption == "metadata":
            return checkpoint._replace(metadata=[])
        state = deepcopy(checkpoint.checkpoint)
        if corruption == "channel_values_missing":
            state.pop("channel_values")
        elif corruption == "channel_values_non_mapping":
            state["channel_values"] = []
        elif corruption == "messages_missing":
            state["channel_values"].pop("messages")
        elif corruption == "messages_empty":
            state["channel_values"]["messages"] = []
        elif corruption == "messages_bare_ai":
            state["channel_values"]["messages"] = AIMessage(content="bare")
        else:
            state["channel_values"]["messages"] = "not-a-list"
        return checkpoint._replace(checkpoint=state)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_shape)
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


async def test_canonical_head_rejects_non_message_after_ai_tail() -> None:
    checkpointer = create_memory_checkpointer()
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(thread_id),
        turn_id=str(turn_id),
        content="Invalid canonical tail",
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
            _append_invalid_message_tail,
        )
    )
    with pytest.raises(CanonicalCheckpointError, match="does not end"):
        await history.resolve_canonical_head(
            thread_id=thread_id,
            assistant_message=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_id,
                assistant_id=assistant_id,
                checkpoint_id=ref.checkpoint_id,
            ),
        )


async def _two_turn_canonical_branch():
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
async def test_checkpoint_before_turn_rejects_invalid_predecessor(
    corruption: str,
) -> None:
    (
        checkpointer,
        thread_id,
        target_turn_id,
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
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=target_turn_id,
            canonical_assistant=assistant,
        )


@pytest.mark.parametrize(
    ("metadata_key", "invalid_value"),
    [
        (CHAT_THREAD_ID_METADATA_KEY, "wrong-thread"),
        (PDF_CHAT_CHECKPOINT_NS_METADATA_KEY, "wrong-namespace"),
    ],
)
async def test_checkpoint_before_turn_rejects_invalid_internal_parent_metadata(
    metadata_key: str,
    invalid_value: str,
) -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_ids = [uuid4() for _ in range(3)]
    assistant_ids = [uuid4() for _ in range(3)]
    refs = []
    checkpoint_id = None
    for index, (turn_id, assistant_id) in enumerate(zip(turn_ids, assistant_ids)):
        await _run_turn(
            checkpointer,
            thread_id=str(thread_id),
            turn_id=str(turn_id),
            content=f"Question {index + 1}",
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

    def corrupt_internal_parent(checkpoint: CheckpointTuple) -> CheckpointTuple:
        if (
            checkpoint.config["configurable"].get("checkpoint_id")
            != refs[0].checkpoint_id
        ):
            return checkpoint
        metadata = deepcopy(checkpoint.metadata)
        metadata[metadata_key] = invalid_value
        return checkpoint._replace(metadata=metadata)

    corrupt_history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_internal_parent)
    )
    with pytest.raises(CanonicalCheckpointError, match="ancestry application"):
        await corrupt_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_ids[2],
            canonical_assistant=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_ids[2],
                assistant_id=assistant_ids[2],
                checkpoint_id=refs[2].checkpoint_id,
            ),
        )


@pytest.mark.parametrize(
    ("metadata_key", "invalid_value"),
    [
        (CHAT_TURN_ID_METADATA_KEY, None),
        (CHAT_TURN_ID_METADATA_KEY, 7),
        (CHAT_TURN_ID_METADATA_KEY, "   "),
        (CHAT_TURN_ID_METADATA_KEY, "not-a-uuid"),
        (CHAT_ASSISTANT_RUN_ID_METADATA_KEY, None),
        (CHAT_ASSISTANT_RUN_ID_METADATA_KEY, 7),
        (CHAT_ASSISTANT_RUN_ID_METADATA_KEY, "   "),
        (CHAT_ASSISTANT_RUN_ID_METADATA_KEY, "not-a-uuid"),
    ],
)
async def test_checkpoint_before_turn_rejects_invalid_internal_parent_identity(
    metadata_key: str,
    invalid_value: object,
) -> None:
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    thread_id = uuid4()
    turn_ids = [uuid4() for _ in range(3)]
    assistant_ids = [uuid4() for _ in range(3)]
    refs = []
    checkpoint_id = None
    for index, (turn_id, assistant_id) in enumerate(zip(turn_ids, assistant_ids)):
        await _run_turn(
            checkpointer,
            thread_id=str(thread_id),
            turn_id=str(turn_id),
            content=f"Question {index + 1}",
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

    def corrupt_internal_parent(checkpoint: CheckpointTuple) -> CheckpointTuple:
        if (
            checkpoint.config["configurable"].get("checkpoint_id")
            != refs[0].checkpoint_id
        ):
            return checkpoint
        metadata = deepcopy(checkpoint.metadata)
        if invalid_value is None:
            metadata.pop(metadata_key, None)
        else:
            metadata[metadata_key] = invalid_value
        return checkpoint._replace(metadata=metadata)

    corrupt_history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_internal_parent)
    )
    with pytest.raises(CanonicalCheckpointError):
        await corrupt_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_ids[2],
            canonical_assistant=_assistant_row(
                thread_id=thread_id,
                turn_id=turn_ids[2],
                assistant_id=assistant_ids[2],
                checkpoint_id=refs[2].checkpoint_id,
            ),
        )


@pytest.mark.parametrize("malformed_parent", [False, True])
async def test_checkpoint_before_turn_normalizes_broken_parent_ancestry(
    malformed_parent: bool,
) -> None:
    (
        checkpointer,
        thread_id,
        target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def corrupt_parent(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != head_id:
            return checkpoint
        parent_config = (
            {"not_configurable": {}}
            if malformed_parent
            else {"configurable": {"checkpoint_id": "missing-parent"}}
        )
        return checkpoint._replace(parent_config=parent_config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_parent)
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=target_turn_id,
            canonical_assistant=assistant,
        )


async def test_checkpoint_before_turn_rejects_blank_parent_checkpoint_id() -> None:
    (
        checkpointer,
        thread_id,
        target_turn_id,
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
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=target_turn_id,
            canonical_assistant=assistant,
        )


@pytest.mark.parametrize("corruption", ["thread", "namespace"])
async def test_checkpoint_before_turn_rejects_parent_config_outside_scope(
    corruption: str,
) -> None:
    (
        checkpointer,
        thread_id,
        target_turn_id,
        _predecessor_id,
        head_id,
        assistant,
    ) = await _two_turn_canonical_branch()

    def corrupt_parent_scope(checkpoint: CheckpointTuple) -> CheckpointTuple:
        checkpoint_id = checkpoint.config["configurable"].get("checkpoint_id")
        if checkpoint_id != head_id or checkpoint.parent_config is None:
            return checkpoint
        parent_config = deepcopy(checkpoint.parent_config)
        configurable = parent_config["configurable"]
        if corruption == "thread":
            configurable["thread_id"] = "pdf_chat_agent_v2:wrong-thread"
        else:
            configurable["checkpoint_ns"] = "wrong-namespace"
        return checkpoint._replace(parent_config=parent_config)

    history = PdfChatCheckpointHistory(
        checkpointer=_CheckpointReadProxy(checkpointer, corrupt_parent_scope)
    )
    with pytest.raises(CanonicalCheckpointError):
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=target_turn_id,
            canonical_assistant=assistant,
        )


async def test_checkpoint_before_turn_rejects_cyclic_parent_ancestry() -> None:
    (
        checkpointer,
        thread_id,
        target_turn_id,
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
        await history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=target_turn_id,
            canonical_assistant=assistant,
        )


async def test_fork_thread_copies_checkpoint_ancestry_and_continues_independently() -> (
    None
):
    checkpointer = create_memory_checkpointer()
    history = PdfChatCheckpointHistory(checkpointer=checkpointer)
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()
    first_human_id = uuid4()
    second_human_id = uuid4()
    first_assistant_id = uuid4()
    second_assistant_id = uuid4()
    target_first_human_id = uuid4()
    target_second_human_id = uuid4()
    target_first_assistant_id = uuid4()
    target_second_assistant_id = uuid4()

    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(first_turn_id),
        content="First question",
        message_id=str(first_human_id),
        assistant_run_id=str(first_assistant_id),
    )
    first_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=first_turn_id,
        assistant_run_id=first_assistant_id,
    )
    await _run_turn(
        checkpointer,
        thread_id=str(source_thread_id),
        turn_id=str(second_turn_id),
        content="Second question",
        message_id=str(second_human_id),
        checkpoint_id=first_ref.checkpoint_id,
        assistant_run_id=str(second_assistant_id),
    )
    second_ref = await history.canonical_ref_for_completed_assistant(
        thread_id=source_thread_id,
        turn_id=second_turn_id,
        assistant_run_id=second_assistant_id,
    )
    await checkpointer.aput_writes(
        pdf_chat_agent_config(
            str(source_thread_id),
            checkpoint_id=first_ref.checkpoint_id,
        ),
        [
            (
                "messages",
                [
                    HumanMessage(content="pending human", id=str(first_human_id)),
                    AIMessage(
                        content="pending assistant",
                        id=str(first_assistant_id),
                    ),
                ],
            )
        ],
        "pending-task",
    )
    source_first_before = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=first_ref.checkpoint_id,
    )
    source_second_before = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=second_ref.checkpoint_id,
    )
    source_first_tuple = await checkpointer.aget_tuple(
        pdf_chat_agent_config(
            str(source_thread_id), checkpoint_id=first_ref.checkpoint_id
        )
    )
    assert source_first_tuple is not None
    assert source_first_tuple.pending_writes is not None
    source_pending_before = source_first_tuple.pending_writes[0][2]
    assert isinstance(source_pending_before, list)
    assert [message.id for message in source_pending_before] == [
        str(first_human_id),
        str(first_assistant_id),
    ]
    message_id_map = {
        first_human_id: target_first_human_id,
        second_human_id: target_second_human_id,
        first_assistant_id: target_first_assistant_id,
        second_assistant_id: target_second_assistant_id,
    }

    copied_ref = await history.fork_thread_at_assistant_turn(
        source_thread_id=source_thread_id,
        target_thread_id=target_thread_id,
        canonical_ref=second_ref,
        message_id_map=message_id_map,
    )

    assert copied_ref == CanonicalCheckpointRef(
        checkpoint_id=second_ref.checkpoint_id,
        turn_id=second_turn_id,
        producer_assistant_run_id=target_second_assistant_id,
    )
    fork_second_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=copied_ref.checkpoint_id,
    )
    assert [
        (type(message), message.id, message.content) for message in fork_second_messages
    ] == [
        (HumanMessage, str(target_first_human_id), "First question"),
        (AIMessage, str(target_first_assistant_id), "Echo: First question"),
        (HumanMessage, str(target_second_human_id), "Second question"),
        (AIMessage, str(target_second_assistant_id), "Echo: Second question"),
    ]

    fork_first = await checkpointer.aget_tuple(
        pdf_chat_agent_config(
            str(target_thread_id), checkpoint_id=first_ref.checkpoint_id
        )
    )
    assert fork_first is not None
    fork_first_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=first_ref.checkpoint_id,
    )
    assert [
        (type(message), message.id, message.content) for message in fork_first_messages
    ] == [
        (HumanMessage, str(target_first_human_id), "First question"),
        (AIMessage, str(target_first_assistant_id), "Echo: First question"),
    ]
    assert fork_first.pending_writes is not None
    pending_messages = fork_first.pending_writes[0][2]
    assert isinstance(pending_messages, list)
    assert [
        (type(message), message.id, message.content) for message in pending_messages
    ] == [
        (HumanMessage, str(target_first_human_id), "pending human"),
        (AIMessage, str(target_first_assistant_id), "pending assistant"),
    ]

    assert await history.resolve_canonical_head(
        thread_id=target_thread_id,
        assistant_message=_assistant_row(
            thread_id=target_thread_id,
            turn_id=first_turn_id,
            assistant_id=target_first_assistant_id,
            checkpoint_id=first_ref.checkpoint_id,
        ),
    ) == CanonicalCheckpointRef(
        checkpoint_id=first_ref.checkpoint_id,
        turn_id=first_turn_id,
        producer_assistant_run_id=target_first_assistant_id,
    )

    before_second = await history.checkpoint_before_turn(
        thread_id=target_thread_id,
        turn_id=second_turn_id,
        canonical_assistant=_assistant_row(
            thread_id=target_thread_id,
            turn_id=second_turn_id,
            assistant_id=target_second_assistant_id,
            checkpoint_id=copied_ref.checkpoint_id,
        ),
    )
    assert before_second is not None
    before_second_messages = await _checkpoint_messages(
        checkpointer,
        thread_id=str(target_thread_id),
        checkpoint_id=before_second.checkpoint_id,
    )
    assert [message.content for message in before_second_messages] == [
        "First question",
        "Echo: First question",
    ]

    third_turn_id = uuid4()
    third_human_id = uuid4()
    third_assistant_id = uuid4()
    await _run_turn(
        checkpointer,
        thread_id=str(target_thread_id),
        turn_id=str(third_turn_id),
        content="Fork-only question",
        message_id=str(third_human_id),
        checkpoint_id=copied_ref.checkpoint_id,
        assistant_run_id=str(third_assistant_id),
    )
    fork_latest = await checkpointer.aget_tuple(
        pdf_chat_agent_config(str(target_thread_id))
    )
    assert fork_latest is not None
    fork_messages = fork_latest.checkpoint["channel_values"]["messages"]
    assert [
        (type(message), message.id, message.content) for message in fork_messages
    ] == [
        (HumanMessage, str(target_first_human_id), "First question"),
        (AIMessage, str(target_first_assistant_id), "Echo: First question"),
        (HumanMessage, str(target_second_human_id), "Second question"),
        (AIMessage, str(target_second_assistant_id), "Echo: Second question"),
        (HumanMessage, str(third_human_id), "Fork-only question"),
        (AIMessage, str(third_assistant_id), "Echo: Fork-only question"),
    ]

    source_first_after = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=first_ref.checkpoint_id,
    )
    source_second_after = await _checkpoint_messages(
        checkpointer,
        thread_id=str(source_thread_id),
        checkpoint_id=second_ref.checkpoint_id,
    )
    assert [
        (type(message), message.id, message.content) for message in source_first_after
    ] == [
        (type(message), message.id, message.content) for message in source_first_before
    ]
    assert [
        (type(message), message.id, message.content) for message in source_second_after
    ] == [
        (type(message), message.id, message.content) for message in source_second_before
    ]
    source_first_tuple_after = await checkpointer.aget_tuple(
        pdf_chat_agent_config(
            str(source_thread_id), checkpoint_id=first_ref.checkpoint_id
        )
    )
    assert source_first_tuple_after is not None
    assert source_first_tuple_after.pending_writes is not None
    source_pending_after = source_first_tuple_after.pending_writes[0][2]
    assert isinstance(source_pending_after, list)
    assert [
        (type(message), message.id, message.content) for message in source_pending_after
    ] == [
        (HumanMessage, str(first_human_id), "pending human"),
        (AIMessage, str(first_assistant_id), "pending assistant"),
    ]


async def test_checkpoint_before_turn_follows_branch_parent() -> None:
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
    branch_parent_ref = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=replaced_turn_id,
        canonical_assistant=_assistant_row(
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

    checkpoint_ref = await history.checkpoint_before_turn(
        thread_id=thread_id,
        turn_id=replacement_turn_id,
        canonical_assistant=_assistant_row(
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
