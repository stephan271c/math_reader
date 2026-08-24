from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import CheckpointTuple
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401 - configure every ORM relationship

from app.chat.checkpoints import CanonicalCheckpointError, canonical_ref_from_assistant
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_preflight import (
    RetainedCheckpointPreflightError,
    RetainedCheckpointStatus,
    audit_retained_checkpoint_heads,
    require_retained_checkpoint_heads,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
)
from app.chat.context.assistant_metadata import (
    AssistantStepStartPart,
    AssistantTextPart,
    assistant_message_metadata,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionDecodeError,
    ChatSelectionPage,
    ChatSelectionRect,
    compact_chat_selections_from_storage,
    compact_chat_selections_to_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.models import ChatThreadCreationRequest
from app.documents.models import DocumentChatAnchor
from app.chat.public_metadata import project_public_chat_message_metadata
from tests.app.chat_message_test_support import stage_synthetic_chat_message
from tests.app.factories import AppTestFactory


def _selection() -> ChatSelection:
    return ChatSelection(
        document_id=uuid4(),
        document_title="Historical title",
        pages=(
            ChatSelectionPage(
                page_index=2,
                rects=(ChatSelectionRect(x0=1, y0=2, x1=3, y1=4),),
            ),
        ),
        text="Selected theorem",
    )


def test_compact_selection_storage_contains_only_product_attachment_fields() -> None:
    stored = compact_chat_selections_to_storage((_selection(),))

    assert set(stored[0]) == {
        "document_id",
        "document_title",
        "selected_text",
        "pages",
    }
    hydrated = compact_chat_selections_from_storage(stored, require_non_empty=True)
    assert hydrated[0].text == "Selected theorem"
    assert not hasattr(hydrated[0], "source_offsets")
    assert not hasattr(hydrated[0], "sentence_indices")

    with pytest.raises(ChatSelectionDecodeError):
        compact_chat_selections_from_storage(
            [stored[0] | {"source_offsets": {"start": 1, "end": 2}}]
        )


def test_compact_tables_drop_replay_provenance_and_generic_timestamps() -> None:
    assert "turn_context_json" not in ChatMessage.__table__.c
    assert "created_at" not in ChatMessage.__table__.c
    assert "updated_at" not in ChatMessage.__table__.c
    assert "created_at" not in ChatThreadCreationRequest.__table__.c
    assert "updated_at" not in ChatThreadCreationRequest.__table__.c
    assert "source_offsets_json" not in DocumentChatAnchor.__table__.c
    assert "sentence_indices_json" not in DocumentChatAnchor.__table__.c
    message_fk = next(
        foreign_key
        for foreign_key in DocumentChatAnchor.__table__.foreign_key_constraints
        if tuple(foreign_key.column_keys) == ("message_id",)
    )
    assert message_fk.ondelete == "CASCADE"
    submitted_check = next(
        constraint
        for constraint in DocumentChatAnchor.__table__.constraints
        if constraint.name
        == "ck_document_chat_anchors_linked_submitted_selection_index"
    )
    assert "message_id IS NOT NULL AND selection_index IS NOT NULL" in str(
        submitted_check.sqltext  # type: ignore[attr-defined]
    )


def test_assistant_metadata_has_one_display_authority_and_id_only_checkpoint() -> None:
    metadata = assistant_message_metadata(
        ui_parts=(AssistantTextPart(type="text", text="answer", state="done"),),
        citation_context=None,
        checkpoint_id="checkpoint-1",
    )

    assert assistant_metadata_to_storage(metadata) == {
        "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
        "checkpoint_id": "checkpoint-1",
    }
    with pytest.raises(ValueError, match="step-start"):
        assistant_message_metadata(
            ui_parts=(AssistantStepStartPart(type="step-start"),),
            citation_context=None,
            checkpoint_id="checkpoint-1",
        )


def test_checkpoint_identity_is_reconstructed_from_owning_assistant_row() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    row = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="",
        canonical_index=1,
        metadata_json={"checkpoint_id": "checkpoint-1"},
        turn_id=turn_id,
    )

    assert canonical_ref_from_assistant(row, thread_id=thread_id).to_metadata() == {
        "checkpoint_id": "checkpoint-1",
        "turn_id": str(turn_id),
        "producer_assistant_run_id": str(assistant_id),
    }


def test_missing_checkpoint_reference_does_not_block_history_projection() -> None:
    message_id = uuid4()
    stored = {"ui_parts": [{"type": "text", "text": "still readable", "state": "done"}]}
    assert (
        assistant_metadata_from_storage(stored, message_id=message_id).checkpoint_id
        is None
    )
    projected = project_public_chat_message_metadata(
        message_id=message_id,
        role=ChatMessageRole.ai,
        metadata=stored,
    )
    assert projected is not None
    assert projected.ui_parts[0].text == "still readable"  # type: ignore[union-attr]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("checkpoint_available", "expected_status"),
    [
        (True, RetainedCheckpointStatus.PRESENT),
        (False, RetainedCheckpointStatus.MISSING_CHECKPOINT),
    ],
)
async def test_external_checkpoint_preflight_classifies_present_and_missing_heads(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    *,
    checkpoint_available: bool,
    expected_status: RetainedCheckpointStatus,
) -> None:
    _, thread_id = await app_factory.create_thread()
    assistant_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="",
            turn_id=turn_id,
            metadata_json={"checkpoint_id": "retained-checkpoint"},
        )
        await session.commit()

    class _Resolver:
        async def resolve_canonical_head(
            self,
            *,
            thread_id: object,
            assistant_message: object,
        ) -> object:
            del thread_id, assistant_message
            if not checkpoint_available:
                raise CanonicalCheckpointError("checkpoint is absent")
            return object()

    async with session_factory() as session:
        report = await audit_retained_checkpoint_heads(
            session=session,
            checkpoint_history=_Resolver(),  # type: ignore[arg-type]
        )

    assert len(report.entries) == 1
    assert report.entries[0].status is expected_status
    assert report.entries[0].checkpoint_id == "retained-checkpoint"
    assert bool(report.unsupported) is (not checkpoint_available)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corruption",
    [
        None,
        "config_thread",
        "metadata_thread",
        "config_namespace",
        "metadata_namespace",
        "checkpoint_id",
        "turn",
        "producer",
        "non_ai",
    ],
)
async def test_checkpoint_preflight_enforces_canonical_head_semantics(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    corruption: str | None,
) -> None:
    _, thread_id = await app_factory.create_thread()
    assistant_id = uuid4()
    turn_id = uuid4()
    checkpoint_id = "canonical-head"
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="",
            turn_id=turn_id,
            metadata_json={"checkpoint_id": checkpoint_id},
        )
        await session.commit()

    checkpoint = CheckpointTuple(
        config={
            "configurable": {
                "thread_id": (
                    "wrong-thread"
                    if corruption == "config_thread"
                    else f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
                ),
                "checkpoint_ns": ("wrong" if corruption == "config_namespace" else ""),
                "checkpoint_id": (
                    "wrong-checkpoint"
                    if corruption == "checkpoint_id"
                    else checkpoint_id
                ),
            }
        },
        checkpoint={
            "channel_values": {
                "messages": [
                    (
                        HumanMessage(content="not complete")
                        if corruption == "non_ai"
                        else AIMessage(content="complete", id=str(assistant_id))
                    )
                ]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: (
                str(uuid4()) if corruption == "metadata_thread" else str(thread_id)
            ),
            CHAT_TURN_ID_METADATA_KEY: str(
                uuid4() if corruption == "turn" else turn_id
            ),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(
                uuid4() if corruption == "producer" else assistant_id
            ),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: (
                "wrong"
                if corruption == "metadata_namespace"
                else PDF_CHAT_CHECKPOINT_NS
            ),
        },
    )

    class _Checkpointer:
        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    async with session_factory() as session:
        report = await audit_retained_checkpoint_heads(
            session=session,
            checkpoint_history=PdfChatCheckpointHistory(
                checkpointer=_Checkpointer()  # type: ignore[arg-type]
            ),
        )

    if corruption is None:
        assert report.entries[0].status is RetainedCheckpointStatus.PRESENT
        require_retained_checkpoint_heads(report)
    else:
        assert report.entries[0].status is RetainedCheckpointStatus.MISSING_CHECKPOINT
        with pytest.raises(RetainedCheckpointPreflightError):
            require_retained_checkpoint_heads(report)


@pytest.mark.asyncio
async def test_regeneration_input_is_loaded_from_checkpoint_messages() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    assistant_id = uuid4()
    checkpoint_id = "checkpoint-1"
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
                    SystemMessage(content="generated page context"),
                    HumanMessage(content="original", id=str(human_id)),
                    AIMessage(content="answer", id=str(assistant_id)),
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

    assistant = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="",
        canonical_index=1,
        metadata_json={"checkpoint_id": checkpoint_id},
        turn_id=turn_id,
    )

    history = PdfChatCheckpointHistory(
        checkpointer=_Checkpointer()  # type: ignore[arg-type]
    )
    with pytest.raises(CanonicalCheckpointError, match="truncated"):
        await history.replay_turn_input(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
            human_message_id=human_id,
            replacement_human_content="edited",
        )

    replay = await history.replay_turn_input(
        thread_id=thread_id,
        canonical_final_assistant=assistant,
        human_message_id=human_id,
        replacement_human_content="edited",
        allow_clean_root=True,
    )

    assert replay.base is None
    assert isinstance(replay.messages[-1], HumanMessage)
    assert replay.messages[-1].content == "edited"
    assert all(not isinstance(message, AIMessage) for message in replay.messages)


@pytest.mark.asyncio
async def test_unanswered_noninitial_retry_rejects_truncated_ancestry() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    assistant_run_id = uuid4()
    checkpoint_id = "checkpoint-unanswered"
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
                "messages": [HumanMessage(content="retry", id=str(human_id))]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_run_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
    )

    class _Checkpointer:
        async def alist(self, config: object, *, filter: object):
            del config, filter
            yield checkpoint

        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    human = ChatMessage(
        id=human_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="retry",
        canonical_index=2,
        metadata_json=None,
        turn_id=turn_id,
    )
    with pytest.raises(CanonicalCheckpointError, match="truncated"):
        await PdfChatCheckpointHistory(
            checkpointer=_Checkpointer()  # type: ignore[arg-type]
        ).replay_unanswered_turn_input(
            thread_id=thread_id,
            human_message=human,
        )
