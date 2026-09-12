from __future__ import annotations

from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.repository as chat_repository_module
import app.chat.runs.service as chat_run_service_module
from tests.app.chat.agent.checkpoint_test_support import create_test_checkpoint_history
from app.chat.agent.checkpointer import create_memory_checkpointer
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    ChatWorkspaceStateInvalidError,
    InvalidChatEditError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    AssistantTextPart,
)
from app.chat.context.selection_types import (
    compact_chat_selections_to_storage,
)
from app.chat.runs.service import CanonicalRunBase, ChatRunService
from app.projects.models import ProjectDocument

from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    list_persisted_chat_messages,
    stage_synthetic_chat_message,
)
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_command,
    chat_run_settings,
    chat_submit_command,
    checkpoint_history_dependency,
    workspace_command_fields,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _selection,
    seed_rich_checkpoint_turn,
)


def _malformed_selection_metadata(selection: dict) -> dict:
    return {
        "selections": [
            {
                **selection,
                "unexpected": {"private": True},
            }
        ]
    }


async def test_prepare_edit_rejects_wrong_role_and_accepts_early_human_message(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    message_ids = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(InvalidChatEditError) as exc_info:
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=chat_edit_command(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=message_ids[0],
            payload=chat_edit_command(message="edited first question"),
        )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == tuple(message_ids[1:])


async def test_prepare_edit_preserves_missing_and_foreign_target_classification(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "current question")],
    )
    _, foreign_thread_id = await app_factory.create_thread()
    [foreign_human_id] = await app_factory.seed_messages(
        foreign_thread_id,
        [(ChatMessageRole.human, "foreign question")],
    )

    for target_message_id in (uuid4(), foreign_human_id):
        async with session_factory() as session:
            with pytest.raises(InvalidChatEditError) as exc_info:
                await ChatRunService(
                    session,
                    checkpoint_history_dependency(),
                    settings=chat_run_settings(),
                ).prepare_edit_for_streaming(
                    thread_id=thread_id,
                    human_message_id=target_message_id,
                    payload=chat_edit_command(message="invalid target"),
                )
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "chat_invalid_edit_target"
        assert exc_info.value.detail == "The target message is not a user message."


async def test_prepare_edit_plans_turn_replacement_and_uses_checkpoint_replay(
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
    checkpoint_history = _FakeCheckpointHistory(checkpoint_id="cp-before-edit")

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="new question"),
        )

    assert prepared.turn_id is not None
    assert prepared.canonical_base == CanonicalRunBase.clean_root()
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_update.content == "new question"
    assert prepared.replacement_plan.human_message_update.selections == ()
    assert checkpoint_history.replay_calls == [
        (thread_id, assistant_id, human_id, None)
    ]
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    replacement = prepared.agent_input["messages"][1]
    assert isinstance(replacement, HumanMessage)
    assert replacement.id == str(human_id)
    assert replacement.content == "new question"

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [
        (message.id, message.role, chat_message_text_parts(message))
        for message in messages
    ] == [
        (human_id, ChatMessageRole.human, ("old question",)),
        (assistant_id, ChatMessageRole.ai, ("old answer",)),
    ]


async def test_edit_duplicate_index_zero_is_not_treated_as_initial(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    previous_turn_id = uuid4()
    target_turn_id = uuid4()
    previous_human_id = UUID(int=1)
    previous_assistant_id = UUID(int=2)
    target_human_id = UUID(int=3)
    target_assistant_id = UUID(int=4)
    async with session_factory() as session:
        for message_id, role, content, turn_id in (
            (
                previous_human_id,
                ChatMessageRole.human,
                "previous question",
                previous_turn_id,
            ),
            (
                previous_assistant_id,
                ChatMessageRole.ai,
                "previous answer",
                previous_turn_id,
            ),
            (
                target_human_id,
                ChatMessageRole.human,
                "target question",
                target_turn_id,
            ),
            (
                target_assistant_id,
                ChatMessageRole.ai,
                "target answer",
                target_turn_id,
            ),
        ):
            stage_synthetic_chat_message(
                session,
                message_id=message_id,
                thread_id=thread_id,
                role=role,
                content=content,
                turn_id=turn_id,
                canonical_index=0,
            )
        await session.commit()

    checkpoint_history = _FakeCheckpointHistory()
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=target_human_id,
            payload=chat_edit_command(message="edited target"),
        )

    assert prepared.canonical_base.kind.value == "checkpoint"
    assert (
        prepared.canonical_base.checkpoint_ref == checkpoint_history.resolved_head_ref
    )
    assert (
        prepared.canonical_base.checkpoint_ref.producer_assistant_run_id
        == previous_assistant_id
    )


async def test_edit_selects_target_ancestry_not_raw_latest(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpointer = create_memory_checkpointer()
    history = create_test_checkpoint_history(checkpointer=checkpointer)

    async with session_factory() as session:
        first = await ChatRunService(
            session, history, settings=chat_run_settings()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="First canonical question"),
        )
        await session.commit()
    first_assistant_id = uuid4()
    first_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=first.turn_id,
        human_message_id=first.human_message_id,
        assistant_message_id=first_assistant_id,
        human_content="First canonical question",
        assistant_message=AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "FIRST_PRIVATE_REASONING"},
                {"type": "text", "text": "FIRST_CHECKPOINT_ANSWER"},
            ],
            additional_kwargs={"reasoning_content": "FIRST_PRIVATE_REASONING"},
        ),
    )
    async with session_factory() as session:
        await ChatRepository(session).create_assistant_message(
            message_id=first_assistant_id,
            thread_id=thread_id,
            turn_id=first.turn_id,
            metadata_json=AssistantMessageMetadata(
                ui_parts=(
                    AssistantTextPart(
                        type="text", text="FIRST_SQL_UI_ONLY", state="done"
                    ),
                ),
                checkpoint_id=first_ref.checkpoint_id,
            ),
        )
        await session.commit()
    async with session_factory() as session:
        second = await ChatRunService(
            session, history, settings=chat_run_settings()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Second edit target"),
        )
        await session.commit()
    second_assistant_id = uuid4()
    second_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=second.turn_id,
        human_message_id=second.human_message_id,
        assistant_message_id=second_assistant_id,
        human_content="Second edit target",
        assistant_message=AIMessage(
            content=[
                {"type": "thinking", "thinking": "SECOND_PRIVATE_THINKING"},
                {"type": "text", "text": "SECOND_CHECKPOINT_ANSWER"},
            ],
            additional_kwargs={"encrypted_content": "SECOND_NATIVE_CIPHERTEXT"},
        ),
        checkpoint_ref=first_ref,
    )
    async with session_factory() as session:
        await ChatRepository(session).create_assistant_message(
            message_id=second_assistant_id,
            thread_id=thread_id,
            turn_id=second.turn_id,
            metadata_json=AssistantMessageMetadata(
                ui_parts=(
                    AssistantTextPart(
                        type="text", text="SECOND_SQL_UI_ONLY", state="done"
                    ),
                ),
                checkpoint_id=second_ref.checkpoint_id,
            ),
        )
        await session.commit()

    rogue_ref = await seed_rich_checkpoint_turn(
        checkpointer,
        session_factory=session_factory,
        thread_id=thread_id,
        turn_id=second.turn_id,
        human_message_id=uuid4(),
        assistant_message_id=uuid4(),
        human_content="ROGUE_EDIT_BRANCH_QUESTION",
        assistant_message=AIMessage(content="ROGUE_EDIT_BRANCH_ANSWER"),
        checkpoint_ref=first_ref,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, history, settings=chat_run_settings()
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=second.human_message_id,
            payload=chat_edit_command(message="Edited second question"),
        )

    assert prepared.canonical_base == CanonicalRunBase.checkpoint(first_ref)
    assert prepared.canonical_base.checkpoint_ref != rogue_ref


async def test_edit_admission_atomically_replaces_workspace_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    workspace_admissions: list[object] = []
    context_workspace_states: list[object] = []
    workspace_state_from_input = chat_repository_module.workspace_state_from_input
    resolve_live_turn_context = chat_run_service_module._resolve_live_turn_context

    def count_workspace_admission(**kwargs: Any):
        workspace_state = workspace_state_from_input(**kwargs)
        workspace_admissions.append(workspace_state)
        return workspace_state

    async def record_context_workspace(**kwargs: Any):
        context_workspace_states.append(kwargs["workspace_state"])
        return await resolve_live_turn_context(**kwargs)

    monkeypatch.setattr(
        chat_repository_module,
        "workspace_state_from_input",
        count_workspace_admission,
    )
    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_live_turn_context",
        record_context_workspace,
    )

    async with session_factory() as session:
        await ChatRunService(
            session,
            checkpoint_history_dependency(
                checkpoint_history=_FakeCheckpointHistory(
                    checkpoint_id="cp-before-edit"
                )
            ),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(
                message="new question",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 6},
                ),
            ),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 6}
    assert len(workspace_admissions) == 1
    assert context_workspace_states == [workspace_admissions[0]]
    assert context_workspace_states[0] is workspace_admissions[0]
    assert [
        (message.id, message.role, chat_message_text_parts(message))
        for message in messages
    ] == [
        (human_id, ChatMessageRole.human, ("old question",)),
        (assistant_id, ChatMessageRole.ai, ("old answer",)),
    ]


async def test_invalid_edit_workspace_rolls_back_without_changing_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, foreign_document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 1},
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ChatWorkspaceStateInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
                settings=chat_run_settings(),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(
                    message="new question",
                    **workspace_command_fields(
                        open_document_ids=(foreign_document_id,),
                        active_document_id=foreign_document_id,
                    ),
                ),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await list_persisted_chat_messages(session, thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert [chat_message_text_parts(message) for message in messages] == [
        ("old question",),
        ("old answer",),
    ]


async def test_prepare_edit_rejects_unanswered_human_without_input_checkpoint(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question saved before a crash")],
    )
    checkpoint_history = _FakeCheckpointHistory(
        checkpoint_id=None,
    )

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=checkpoint_history),
                settings=chat_run_settings(),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(message="edited after a crash"),
            )

    assert checkpoint_history.replay_calls == []
    assert checkpoint_history.input_checkpoint_calls == []
    async with session_factory() as session:
        [human] = await list_persisted_chat_messages(session, thread_id)
    assert human.id == human_id
    assert chat_message_text_parts(human) == ("question saved before a crash",)


async def test_prepare_edit_uses_native_input_checkpoint_for_unanswered_human(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question saved before a crash")],
    )
    async with session_factory() as session:
        human = await ChatRepository(session).get_message(thread_id, human_id)
        assert human is not None and human.turn_id is not None
        turn_id = human.turn_id
        await ChatRepository(session).set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            checkpoint_id="native-input-checkpoint",
        )
        await session.commit()
    checkpoint_history = _FakeCheckpointHistory(checkpoint_id=None)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="edited after crash"),
        )

    assert prepared.canonical_base == CanonicalRunBase.clean_root()
    assert prepared.agent_input["messages"][-1].content == "edited after crash"
    assert checkpoint_history.input_checkpoint_calls == [
        (thread_id, human_id, "native-input-checkpoint", None)
    ]


async def test_prepare_edit_reuses_ordered_historical_selections_after_unlink(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    historical_selections = [
        {
            **_selection(document_id),
            "document_title": None,
            "selected_text": "first historical excerpt",
        },
        {
            **_selection(document_id),
            "document_title": None,
            "selected_text": "second historical excerpt",
        },
    ]
    for selection in historical_selections:
        selection.pop("text")
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selections": historical_selections}},
    )

    async with session_factory() as session:
        await session.execute(
            delete(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == document_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
            settings=chat_run_settings(),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="edited after unlink"),
        )

    assert prepared.replacement_plan is not None
    assert (
        compact_chat_selections_to_storage(
            prepared.replacement_plan.human_message_update.selections
        )
        == historical_selections
    )


async def test_prepare_edit_omitted_selections_rejects_malformed_stored_collection(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = _selection()
    malformed_metadata = _malformed_selection_metadata(selection)
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: malformed_metadata},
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

    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
    assert [
        (message.id, message.role, chat_message_text_parts(message))
        for message in messages
    ] == [
        (human_id, ChatMessageRole.human, ("old question",)),
        (assistant_id, ChatMessageRole.ai, ("old answer",)),
    ]
    assert messages[0].metadata_json == malformed_metadata


async def test_prepare_edit_rejects_non_object_human_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    async with session_factory() as session:
        human_message = await session.get(ChatMessage, human_id)
        assert human_message is not None
        human_message.metadata_json = cast(Any, ["not", "an", "object"])
        await session.commit()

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


async def test_prepare_edit_omitted_selections_rejects_empty_rects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    invalid_selection = {
        "document_id": str(uuid4()),
        "document_title": None,
        "selected_text": "selected text",
        "pages": [{"page_index": 0, "rects": []}],
    }
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selections": [invalid_selection]}},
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
