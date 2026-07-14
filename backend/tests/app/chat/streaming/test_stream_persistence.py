from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import AnsweredRegenerationReplacementPlan
from app.chat.streaming.persistence import (
    _assistant_metadata,
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.factories import AppTestFactory


def test_assistant_metadata_includes_ui_parts_citations_and_empty_marker() -> None:
    ui_parts = [{"type": "step-start"}]
    turn_id = uuid4()
    producer_id = uuid4()
    checkpoint = CanonicalCheckpointRef("checkpoint-1", turn_id, producer_id)

    assert _assistant_metadata(
        emitted_text="Answer",
        persisted_ui_parts=ui_parts,
        citation_context={"current_pdf_document_id": "doc-active"},
        canonical_checkpoint=checkpoint,
    ) == {
        "ui_parts": ui_parts,
        "citation_context": {"current_pdf_document_id": "doc-active"},
        "canonical_checkpoint": checkpoint.to_metadata(),
    }
    assert _assistant_metadata(
        emitted_text="", persisted_ui_parts=[], canonical_checkpoint=checkpoint
    ) == {
        "canonical_checkpoint": checkpoint.to_metadata(),
        "empty_response": True,
    }
    assert _assistant_metadata(
        emitted_text="Answer", persisted_ui_parts=[], canonical_checkpoint=checkpoint
    ) == {"canonical_checkpoint": checkpoint.to_metadata()}


async def test_persist_assistant_message_revalidates_checkpoint_reference() -> None:
    turn_id = uuid4()
    assistant_id = uuid4()
    invalid_ref = object.__new__(CanonicalCheckpointRef)
    object.__setattr__(invalid_ref, "checkpoint_id", "   ")
    object.__setattr__(invalid_ref, "turn_id", turn_id)
    object.__setattr__(invalid_ref, "producer_assistant_run_id", assistant_id)

    with pytest.raises(ValueError, match="nonblank string"):
        await persist_assistant_message(
            thread_id=uuid4(),
            assistant_message_id=assistant_id,
            turn_id=turn_id,
            emitted_text="not persisted",
            persisted_ui_parts=[],
            canonical_checkpoint=invalid_ref,
        )


@pytest.mark.parametrize(
    ("mismatched_identity", "expected_error"),
    [
        (
            "turn",
            "Canonical checkpoint turn does not match the assistant turn.",
        ),
        (
            "producer",
            "Canonical checkpoint producer does not match the assistant run.",
        ),
    ],
)
async def test_persist_assistant_message_rejects_cross_identity_checkpoint_before_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    mismatched_identity: str,
    expected_error: str,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, previous_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "canonical answer"),
        ],
    )
    async with session_factory() as session:
        previous = await ChatRepository(session).get_message(
            thread_id, previous_assistant_id
        )
        assert previous is not None
        turn_id = previous.turn_id
        assert turn_id is not None

    replacement_id = uuid4()
    checkpoint = CanonicalCheckpointRef(
        checkpoint_id="replacement-checkpoint",
        turn_id=(uuid4() if mismatched_identity == "turn" else turn_id),
        producer_assistant_run_id=(
            uuid4() if mismatched_identity == "producer" else replacement_id
        ),
    )
    with pytest.raises(ValueError) as exc_info:
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=previous_assistant_id,
            ),
            canonical_checkpoint=checkpoint,
        )
    assert str(exc_info.value) == expected_error

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]


def test_citation_context_from_chat_context_uses_current_pdf_document_id() -> None:
    assert citation_context_from_chat_context(
        _pdf_chat_context(
            project_id=str(uuid4()),
            current_pdf_document_id="  doc-active  ",
        )
    ) == {"current_pdf_document_id": "doc-active"}
    assert (
        citation_context_from_chat_context(
            _pdf_chat_context(
                project_id=str(uuid4()),
                current_pdf_document_id="   ",
            )
        )
        is None
    )
    assert (
        citation_context_from_chat_context(_pdf_chat_context(project_id=str(uuid4())))
        is None
    )


def test_stream_message_metadata_includes_backend_id_and_optional_citation() -> None:
    assistant_message_id = uuid4()

    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context=None,
    ) == {"backend_message_id": str(assistant_message_id)}
    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "backend_message_id": str(assistant_message_id),
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }


async def test_assistant_database_failure_preserves_previous_canonical_assistant(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, previous_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "canonical answer"),
        ],
    )
    async with session_factory() as session:
        previous = await ChatRepository(session).get_message(
            thread_id, previous_assistant_id
        )
        assert previous is not None
        turn_id = previous.turn_id
        assert turn_id is not None

    async def fail_create_message(self, **kwargs):
        del self, kwargs
        raise RuntimeError("assistant insert failed")

    monkeypatch.setattr(ChatRepository, "create_message", fail_create_message)
    replacement_id = uuid4()
    with pytest.raises(RuntimeError, match="assistant insert failed"):
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=previous_assistant_id,
            ),
            canonical_checkpoint=CanonicalCheckpointRef(
                checkpoint_id="provisional-checkpoint",
                turn_id=turn_id,
                producer_assistant_run_id=replacement_id,
            ),
        )

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (previous_assistant_id, "canonical answer"),
    ]
