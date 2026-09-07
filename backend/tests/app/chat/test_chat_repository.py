from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.assistant_metadata import (
    AssistantTextPart,
    assistant_message_metadata,
)
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import StoredTextPart
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    apply_replacement_plan,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    decoded_chat_message_parts,
    list_persisted_chat_messages,
)
from tests.app.factories import AppTestFactory


async def test_repository_persists_only_current_visible_message_contracts(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            content="question",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=assistant_id,
            turn_id=turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(AssistantTextPart(type="text", text="answer", state="done"),),
                citation_context=None,
                checkpoint_id="checkpoint-1",
            ),
        )
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert history is not None
    assert [message.id for message in messages] == [human_id, assistant_id]
    assert [message.turn_id for message in messages] == [turn_id, turn_id]
    assert history.messages == tuple(messages)
    assert [chat_message_text_parts(message) for message in messages] == [
        ("question",),
        ("answer",),
    ]
    assert [part.id for part in decoded_chat_message_parts(messages[0]).parts] == [
        f"part-{human_id}-0"
    ]
    assert [part.id for part in decoded_chat_message_parts(messages[1]).parts] == [
        f"part-{assistant_id}-0"
    ]
    assert [message.search_text for message in messages] == ["question", "answer"]
    assert all("search_text" not in message.parts_json for message in messages)
    assert messages[0].metadata_json is None
    assert messages[1].metadata_json == {"checkpoint_id": "checkpoint-1"}


async def test_canonical_revision_advances_and_rolls_back_with_transcript(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="rolled back",
            turn_id=uuid4(),
        )
        await repository.advance_canonical_revision(thread_id)
        await session.rollback()

    async with session_factory() as session:
        repository = ChatRepository(session)
        history = await repository.read_canonical_history(thread_id)
        assert history is not None
        assert history.canonical_revision == 0
        assert history.messages == ()
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=uuid4(),
            content="committed",
            turn_id=uuid4(),
        )
        await repository.advance_canonical_revision(thread_id)
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
    assert history is not None
    assert history.canonical_revision == 1
    assert [chat_message_text_parts(message) for message in history.messages] == [
        ("committed",)
    ]


async def test_human_edit_and_delete_keep_parts_as_the_only_transcript(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    original_turn_id = uuid4()
    edited_turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        human = await repository.create_human_message(
            thread_id=thread_id,
            message_id=human_id,
            content="before edit",
            turn_id=original_turn_id,
        )
        assistant = await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=assistant_id,
            turn_id=original_turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(
                    AssistantTextPart(type="text", text="old answer", state="done"),
                ),
                citation_context=None,
                checkpoint_id="checkpoint-before-edit",
            ),
        )
        await session.commit()
        await repository.update_human_message_for_edit(
            human,
            content="after edit",
            selections=(),
            turn_id=edited_turn_id,
        )
        await repository.delete_messages((assistant,))
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        history = await repository.read_canonical_history(thread_id)
        assert history is not None
        assert [message.id for message in history.messages] == [human_id]
        [edited] = history.messages
        [text_part] = decoded_chat_message_parts(edited).parts
        assert isinstance(text_part, StoredTextPart)
        assert (text_part.id, text_part.text, text_part.state) == (
            f"part-{human_id}-0",
            "after edit",
            "completed",
        )
        assert edited.turn_id == edited_turn_id
        assert edited.metadata_json is None
        assert edited.search_text == normalize_search_text("after edit")
        assert "search_text" not in edited.parts_json
        await repository.delete_messages((edited,))
        await session.commit()

    async with session_factory() as session:
        history = await ChatRepository(session).read_canonical_history(thread_id)
    assert history is not None
    assert history.messages == ()


async def test_regeneration_replaces_the_assistant_projection_atomically(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    old_assistant_id = uuid4()
    new_assistant_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=thread_id,
            message_id=human_id,
            content="question",
            turn_id=turn_id,
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=old_assistant_id,
            turn_id=turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(
                    AssistantTextPart(type="text", text="old cobalt", state="done"),
                ),
                citation_context=None,
                checkpoint_id="old-checkpoint",
            ),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=old_assistant_id,
            ),
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=new_assistant_id,
            turn_id=turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(
                    AssistantTextPart(type="text", text="new yttrium", state="done"),
                ),
                citation_context=None,
                checkpoint_id="new-checkpoint",
            ),
        )
        await session.commit()

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)

    assert [(message.id, message.search_text) for message in messages] == [
        (human_id, "question"),
        (new_assistant_id, "new yttrium"),
    ]
    assert all("cobalt" not in message.search_text for message in messages)


async def test_list_messages_by_ids_preserves_requested_order_and_scope(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    first_id, second_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(second_id, first_id),
        )
        with pytest.raises(ChatMessagesMissingError):
            await repository.list_messages_by_ids(
                thread_id=thread_id,
                message_ids=(uuid4(),),
            )

    assert [message.id for message in messages] == [second_id, first_id]
