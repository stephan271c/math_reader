from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401 - configure every ORM relationship

from app.chat.checkpoints import CanonicalCheckpointError, canonical_ref_from_assistant
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.agent.pdf_chat import PdfChatAgent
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
    pdf_chat_agent_config,
)
from app.chat.context.assistant_metadata import (
    AssistantMetadataDecodeError,
    AssistantTextPart,
    assistant_message_metadata,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionPage,
    ChatSelectionRect,
    compact_chat_selections_from_storage,
    compact_chat_selections_to_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.documents.models import DocumentChatAnchor
from app.chat.public_metadata import (
    CurrentChatMessageMetadataInvalidError,
    project_public_chat_message_metadata,
)
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    stage_synthetic_chat_message,
)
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
    selection = _selection()
    stored = compact_chat_selections_to_storage((selection,))

    assert set(stored[0]) == {
        "document_id",
        "document_title",
        "selected_text",
        "pages",
    }
    hydrated = compact_chat_selections_from_storage(stored, require_non_empty=True)
    assert hydrated == [selection]


def test_document_chat_anchor_enforces_linked_selection_ownership() -> None:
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
        "checkpoint_id": "checkpoint-1",
    }


def test_checkpoint_identity_is_reconstructed_from_owning_assistant_row() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    row = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        parts_json={
            "schema_version": 1,
            "parts": [
                {
                    "id": f"part-{assistant_id}-0",
                    "type": "text",
                    "text": "answer",
                    "state": "completed",
                }
            ],
        },
        search_text="answer",
        canonical_index=1,
        metadata_json={"checkpoint_id": "checkpoint-1"},
        turn_id=turn_id,
    )

    assert canonical_ref_from_assistant(row, thread_id=thread_id).to_metadata() == {
        "checkpoint_id": "checkpoint-1",
        "turn_id": str(turn_id),
        "producer_assistant_run_id": str(assistant_id),
    }


def test_transcript_parts_are_rejected_from_message_metadata() -> None:
    message_id = uuid4()
    stored = {"ui_parts": [{"type": "text", "text": "still readable", "state": "done"}]}
    with pytest.raises(AssistantMetadataDecodeError):
        assistant_metadata_from_storage(stored, message_id=message_id)
    with pytest.raises(CurrentChatMessageMetadataInvalidError):
        project_public_chat_message_metadata(
            message_id=message_id,
            role=ChatMessageRole.ai,
            metadata=stored,
        )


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
@pytest.mark.parametrize("checkpoint_complete", [True, False])
async def test_checkpoint_preflight_reports_native_state_without_losing_sql_history(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    *,
    checkpoint_complete: bool,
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
            content="Retained SQL answer",
            turn_id=turn_id,
            metadata_json={"checkpoint_id": checkpoint_id},
        )
        await session.commit()

    snapshot = StateSnapshot(
        values={
            "messages": [
                AIMessage(content="complete", id=str(assistant_id))
                if checkpoint_complete
                else HumanMessage(content="not complete")
            ]
        },
        next=(),
        config=pdf_chat_agent_config(str(thread_id), checkpoint_id=checkpoint_id),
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

    async with session_factory() as session:
        report = await audit_retained_checkpoint_heads(
            session=session,
            checkpoint_history=PdfChatCheckpointHistory(
                agent=agent, checkpointer=create_memory_checkpointer()
            ),
        )
        retained_assistant = await session.get(ChatMessage, assistant_id)
        assert retained_assistant is not None
        assert chat_message_text_parts(retained_assistant) == ("Retained SQL answer",)
        assert retained_assistant.metadata_json == {"checkpoint_id": checkpoint_id}

    assert len(report.entries) == 1
    agent.aget_state.assert_awaited_once_with(
        pdf_chat_agent_config(str(thread_id), checkpoint_id=checkpoint_id)
    )
    if checkpoint_complete:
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
    snapshot = StateSnapshot(
        values={
            "messages": [
                SystemMessage(content="generated page context"),
                HumanMessage(content="original", id=str(human_id)),
                AIMessage(content="answer", id=str(assistant_id)),
            ]
        },
        next=(),
        config=pdf_chat_agent_config(str(thread_id), checkpoint_id=checkpoint_id),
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

    assistant = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        parts_json={
            "schema_version": 1,
            "parts": [
                {
                    "id": f"part-{assistant_id}-0",
                    "type": "text",
                    "text": "answer",
                    "state": "completed",
                }
            ],
        },
        search_text="answer",
        canonical_index=1,
        metadata_json={"checkpoint_id": checkpoint_id},
        turn_id=turn_id,
    )

    history = PdfChatCheckpointHistory(
        agent=agent, checkpointer=create_memory_checkpointer()
    )
    replay = await history.replay_turn_input(
        thread_id=thread_id,
        canonical_final_assistant=assistant,
        human_message_id=human_id,
        replacement_human_content="edited",
        expected_base=None,
    )

    assert isinstance(replay[-1], HumanMessage)
    assert replay[-1].content == "edited"
    assert all(not isinstance(message, AIMessage) for message in replay)
    assert snapshot.values["messages"][1].content == "original"
