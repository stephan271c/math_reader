from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.selection_types import compact_chat_selection_to_storage
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
)
from app.chat.runs.replacement import EditReplacementPlan
from app.chat.runs.service import CanonicalRunBaseKind, ChatRunService
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    list_persisted_chat_messages,
)
from tests.app.chat_request_helpers import (
    chat_edit_command,
    chat_run_settings,
    checkpoint_history_dependency,
    workspace_command_fields,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory
from tests.app.factories import AppTestFactory


async def test_prepare_edit_replays_checkpoint_input_and_defers_sql_replacement(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(
                checkpoint_history=_FakeCheckpointHistory(
                    replay_human_content="checkpoint-owned old question"
                )
            ),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="new question"),
        )

    assert prepared.canonical_base.kind is CanonicalRunBaseKind.CLEAN_ROOT
    assert isinstance(prepared.replacement_plan, EditReplacementPlan)
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_update.content == "new question"
    [context_message, human_message] = prepared.agent_input["messages"]
    assert isinstance(context_message, SystemMessage)
    assert context_message.content == "checkpoint context"
    assert isinstance(human_message, HumanMessage)
    assert human_message.content == "new question"

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [
        (message.role, chat_message_text_parts(message)) for message in messages
    ] == [
        (ChatMessageRole.human, ("old question",)),
        (ChatMessageRole.ai, ("old answer",)),
    ]


async def test_prepare_edit_preserves_compact_selections_from_human_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = {
        "document_id": str(document_id),
        "document_title": "Document A",
        "selected_text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
    }
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selections": [selection]}},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="new question"),
        )

    assert isinstance(prepared.replacement_plan, EditReplacementPlan)
    assert [
        compact_chat_selection_to_storage(item)
        for item in prepared.replacement_plan.human_message_update.selections
    ] == [selection]
    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert messages[0].metadata_json == {"selections": [selection]}


async def test_prepare_edit_resolves_current_workspace_from_request_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Scoped document"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(
                message="new question",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 3},
                ),
            ),
        )

    assert prepared.context.current_pdf.to_metadata() == {
        "name": "Scoped document",
        "reference": "scoped.pdf",
        "document_id": str(document_id),
        "page": {"page_index": 2, "markdown_window": None},
    }


async def test_prepare_edit_missing_checkpoint_rejects_without_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (
        first_human_id,
        first_assistant_id,
        human_id,
        assistant_id,
    ) = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory(
                        before_human_checkpoint_id=None
                    )
                ),
                settings=chat_run_settings(),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(message="new question"),
            )

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [message.id for message in messages] == [
        first_human_id,
        first_assistant_id,
        human_id,
        assistant_id,
    ]
    assert chat_message_text_parts(messages[2]) == ("old question",)


async def test_prepare_edit_rejects_message_without_turn_id(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        with_turn_ids=False,
    )

    async with session_factory() as session:
        with pytest.raises(ChatTurnReplayUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
                settings=chat_run_settings(),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(message="new question"),
            )
