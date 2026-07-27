from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.generated_snapshots import hydrate_generated_context_snapshot
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.turn_context_shadow import verify_turn_context_snapshots
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
    frozen_model_context_from_metadata,
    project_documents_from_turn_context_metadata,
    reading_position_from_metadata,
    selections_from_turn_context_metadata,
    snapshot_from_generated_context,
)
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.schemas import ChatMessageRead
from tests.app.factories import AppTestFactory


def _reading_draft() -> GeneratedContextMessageDraft:
    snapshot = hydrate_generated_context_snapshot(
        "reading_position",
        {
            "current_pdf": {
                "name": "Paper.pdf",
                "document_id": str(uuid4()),
                "page": {"page_index": 3, "markdown_window": None},
            }
        },
    )
    return GeneratedContextMessageDraft(snapshot=snapshot, content="historical bytes")


def test_turn_context_full_and_empty_round_trip_with_field_specific_tolerance() -> None:
    draft = _reading_draft()
    full = snapshot_from_generated_context(
        selections=(),
        generated_context_drafts=(draft,),
        prior_last_announced_reading_position=None,
    )
    empty = snapshot_from_generated_context(
        selections=(),
        generated_context_drafts=(),
        prior_last_announced_reading_position=full.last_announced_reading_position,
    )

    assert TurnContextSnapshotV1.from_metadata(full.to_metadata()) == full
    assert TurnContextSnapshotV1.from_metadata(empty.to_metadata()) == empty
    assert empty.frozen_model_context == ""
    assert empty.emitted_reading_position is None
    assert empty.last_announced_reading_position == full.emitted_reading_position

    malformed_unrelated = {
        "version": 1,
        "frozen_model_context": "frozen",
        "selections": "malformed but unrelated",
    }
    assert frozen_model_context_from_metadata(malformed_unrelated) == "frozen"
    with pytest.raises(TurnContextSnapshotDecodeError, match="exact V1 fields"):
        TurnContextSnapshotV1.from_metadata(malformed_unrelated)
    assert "turn_context_json" not in ChatMessageRead.model_json_schema()["properties"]


def test_field_projectors_ignore_malformed_unconsumed_snapshot_fields() -> None:
    reading_position = {
        "name": "Paper.pdf",
        "document_id": str(uuid4()),
        "page": {"page_index": 2, "markdown_window": None},
    }
    malformed_unconsumed = {
        "version": 1,
        "frozen_model_context": 123,
        "selections": "malformed",
        "project_documents_added": "malformed",
        "project_documents_changed": "malformed",
        "mentioned_statements": "malformed",
        "emitted_reading_position": "malformed",
        "last_announced_reading_position": reading_position,
    }

    assert selections_from_turn_context_metadata(
        {**malformed_unconsumed, "selections": []}
    ) == ()
    assert project_documents_from_turn_context_metadata(
        {**malformed_unconsumed, "project_documents_added": []},
        changed=False,
    ) == ()
    assert (
        reading_position_from_metadata(
            malformed_unconsumed,
            "last_announced_reading_position",
        ).to_metadata()
        == reading_position
    )


async def test_shadow_verifier_reports_fresh_populated_and_empty_turns(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    first_id = uuid4()
    first_turn_id = uuid4()
    draft = _reading_draft()
    first_snapshot = snapshot_from_generated_context(
        selections=(),
        generated_context_drafts=(draft,),
        prior_last_announced_reading_position=None,
    )
    second_snapshot = snapshot_from_generated_context(
        selections=(),
        generated_context_drafts=(),
        prior_last_announced_reading_position=first_snapshot.last_announced_reading_position,
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="first",
            message_id=first_id,
            turn_context=first_snapshot,
            turn_id=first_turn_id,
        )
        await repository.create_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=first_id,
            turn_id=first_turn_id,
            generated_context_drafts=(draft,),
        )
        await session.flush()
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="second",
            turn_context=second_snapshot,
            turn_id=uuid4(),
        )
        await session.commit()

    async with session_factory() as session:
        report = await verify_turn_context_snapshots(session, limit=10)

    assert report.eligible_humans == 2
    assert report.populated_snapshots == 1
    assert report.empty_snapshots == 1
    assert report.consumed_sidecars == 1
    assert report.anomalies == ()
