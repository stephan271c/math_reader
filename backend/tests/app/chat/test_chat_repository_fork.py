from __future__ import annotations

import pytest
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.assistant_metadata import (
    AssistantTextPart,
    assistant_message_metadata,
)
from app.chat.checkpoints import CanonicalCheckpointError
from app.chat.context.message_metadata_types import HumanChatMessageMetadata
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionPage,
    ChatSelectionRect,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    decoded_chat_message_parts,
    list_persisted_chat_messages,
)
from tests.app.factories import AppTestFactory


async def test_fork_copies_only_visible_prefix_and_explicit_workspace(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Current.pdf"
    )
    _, source_thread_id = await app_factory.create_thread(
        project_id=project_id,
        title="Fork source",
    )
    first_human_id = uuid4()
    first_assistant_id = uuid4()
    first_turn_id = uuid4()
    later_human_id = uuid4()
    selection = ChatSelection(
        document_id=document_id,
        document_title="Current.pdf",
        pages=(
            ChatSelectionPage(
                page_index=0,
                rects=(ChatSelectionRect(x0=1, y0=2, x1=3, y1=4),),
            ),
        ),
        text="Selected fork fact",
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_human_message(
            thread_id=source_thread_id,
            content="First question",
            message_id=first_human_id,
            turn_id=first_turn_id,
            metadata_json=HumanChatMessageMetadata(selections=(selection,)),
        )
        await repository.set_human_input_checkpoint(
            thread_id=source_thread_id,
            human_message_id=first_human_id,
            turn_id=first_turn_id,
            checkpoint_id="checkpoint-input-1",
        )
        await repository.create_assistant_message(
            thread_id=source_thread_id,
            message_id=first_assistant_id,
            turn_id=first_turn_id,
            metadata_json=assistant_message_metadata(
                ui_parts=(
                    AssistantTextPart(type="text", text="First answer", state="done"),
                ),
                citation_context=None,
                checkpoint_id="checkpoint-1",
            ),
        )
        await repository.create_human_message(
            thread_id=source_thread_id,
            content="Later question",
            message_id=later_human_id,
            turn_id=uuid4(),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        target = await repository.get_message(source_thread_id, first_assistant_id)
        assert source_thread is not None and target is not None
        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=target,
            open_document_ids=(document_id,),
            active_document_id=document_id,
            page_by_document_id={document_id: 5},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        fork_messages = await list_persisted_chat_messages(session, fork_thread_id)
        fork_workspace = await repository.get_thread_workspace_read(fork_thread_id)

    assert [
        (message.role, chat_message_text_parts(message)) for message in fork_messages
    ] == [
        (ChatMessageRole.human, ("First question",)),
        (ChatMessageRole.ai, ("First answer",)),
    ]
    assert later_human_id not in clone.message_id_map
    assert set(clone.message_id_map) == {first_human_id, first_assistant_id}
    assert fork_messages[1].metadata_json == {}
    assert fork_messages[0].input_checkpoint_id is None
    assert all(message.turn_id is None for message in fork_messages)
    assert [part.id for part in decoded_chat_message_parts(fork_messages[0]).parts] == [
        f"part-{first_human_id}-0"
    ]
    assert [part.id for part in decoded_chat_message_parts(fork_messages[1]).parts] == [
        f"part-{first_assistant_id}-0"
    ]
    assert all("search_text" not in message.parts_json for message in fork_messages)
    assert [message.search_text for message in fork_messages] == [
        "first question",
        "first answer",
    ]
    assert all(
        "selected fork fact" not in message.search_text for message in fork_messages
    )
    assert fork_messages[0].metadata_json == {
        "selections": [
            {
                "document_id": str(document_id),
                "document_title": "Current.pdf",
                "selected_text": "Selected fork fact",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                    }
                ],
            }
        ]
    }
    assert fork_workspace is not None
    assert fork_workspace.thread.canonical_revision == 1
    assert fork_workspace.workspace_state.open_document_ids == (document_id,)
    assert fork_workspace.workspace_state.active_document_id == document_id
    assert fork_workspace.workspace_state.page_by_document_id == {document_id: 5}


async def test_fork_rejects_malformed_human_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, source_thread_id = await app_factory.create_thread(title="Malformed fork")
    human_id, assistant_id = await app_factory.seed_messages(
        source_thread_id,
        [
            (ChatMessageRole.human, "Question"),
            (ChatMessageRole.ai, "Answer"),
        ],
    )
    async with session_factory() as session:
        human = await session.get(ChatMessage, human_id)
        assert human is not None
        human.metadata_json = {"unsupported": []}
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        target = await repository.get_message(source_thread_id, assistant_id)
        assert source_thread is not None and target is not None
        with pytest.raises(CanonicalCheckpointError, match="canonical human"):
            await repository.fork_thread_at_message(
                source_thread=source_thread,
                assistant_message=target,
                open_document_ids=(),
                active_document_id=None,
                page_by_document_id={},
            )
