from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatWorkspaceStateInvalidError, InvalidChatEditError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import (
    ChatSelectionMetadataInvalidError,
    EditSelectionKind,
    EditSelectionState,
    edited_message_metadata,
)
from app.chat.runs.service import CanonicalRunBase, ChatRunService
from app.chat.schemas import ChatEditRequest

from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_request,
    checkpoint_history_dependency,
    empty_workspace_state_payload,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _expected_selection,
    _selection,
)


def _malformed_selection_metadata(selection: dict) -> dict:
    return {
        "selection": {
            **selection,
            "selection_expansion": {
                "original_offsets": {"start": 0, "end": 1},
                "expanded_offsets": {"start": 0, "end": 2},
                "threshold": 0.5,
                "expanded_statement_indices": [False],
            },
        }
    }


@pytest.mark.parametrize(
    "pages",
    [
        [{"page_index": 0, "rects": []}],
        [{"page_index": "0", "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": 0.0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": True, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": 0, "rects": [{"x0": "1", "y0": 2, "x1": 3, "y1": 4}]}],
    ],
)
def test_chat_edit_request_rejects_explicit_invalid_active_selection(
    pages: list[dict[str, object]],
) -> None:
    with pytest.raises(ValidationError):
        ChatEditRequest(
            message="updated question",
            workspaceState=empty_workspace_state_payload(),
            selection={
                "document_id": str(uuid4()),
                "text": "selected text",
                "pages": pages,
            },
        )


def test_edit_selection_state_contract_controls_next_metadata() -> None:
    selection = {
        "document_id": "doc-1",
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": []}],
    }
    explicit_selection = {
        "document_id": "doc-2",
        "text": "replacement selected text",
        "pages": [{"page_index": 1, "rects": []}],
    }
    human_message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="old question",
        metadata_json={"selection": selection, "other": "metadata"},
    )

    assert edited_message_metadata(
        selection_state=EditSelectionState.omitted(),
        human_message=human_message,
    ) == {"other": "metadata", "selection": selection}
    assert (
        edited_message_metadata(
            selection_state=EditSelectionState.explicit_null(),
            human_message=human_message,
        )
        is None
    )
    assert edited_message_metadata(
        selection_state=EditSelectionState.explicit_selection(explicit_selection),
        human_message=human_message,
    ) == {"selection": explicit_selection}

    with pytest.raises(ValueError, match="explicit_null selection state cannot carry"):
        EditSelectionState(
            kind=EditSelectionKind.EXPLICIT_NULL,
            selection=selection,
        )


async def test_prepare_edit_rejects_wrong_role_or_non_latest_human_message(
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
                session, checkpoint_history_dependency()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=chat_edit_request(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        with pytest.raises(InvalidChatEditError) as exc_info:
            await ChatRunService(
                session, checkpoint_history_dependency()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[0],
                payload=chat_edit_request(message="old human"),
            )
    assert exc_info.value.status_code == 409
    assert "latest user message" in exc_info.value.detail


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
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-before-edit"
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="new question"),
        )

    assert prepared.turn_id is not None
    assert (
        prepared.canonical_base.checkpoint_ref
        == checkpoint_history.before_human_checkpoint_ref
    )
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.human_message_update.content == "new question"
    assert prepared.replacement_plan.human_message_update.metadata_json is None
    assert checkpoint_history.before_turn_calls == [(thread_id, prepared.turn_id)]
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    replacement = prepared.agent_input["messages"][1]
    assert isinstance(replacement, HumanMessage)
    assert replacement.id == str(human_id)
    assert replacement.content == "new question"

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]


async def test_edit_admission_atomically_replaces_workspace_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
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

    async with session_factory() as session:
        await ChatRunService(
            session,
            checkpoint_history_dependency(
                checkpoint_history=_FakeCheckpointHistory(
                    before_human_checkpoint_id="cp-before-edit"
                )
            ),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(
                message="new question",
                workspaceState={
                    "openDocumentIds": [document_id],
                    "activeDocumentId": document_id,
                    "pageByDocumentId": {document_id: 6},
                },
            ),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 6}
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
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
                session, checkpoint_history_dependency()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_request(
                    message="new question",
                    workspaceState={
                        "openDocumentIds": [foreign_document_id],
                        "activeDocumentId": foreign_document_id,
                        "pageByDocumentId": {},
                    },
                ),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert [message.content for message in messages] == ["old question", "old answer"]


async def test_prepare_edit_retries_dangling_human_without_checkpoint(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (human_id,) = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "question saved before a crash")],
    )
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id=None,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="question saved before a crash"),
        )

    assert prepared.canonical_base == CanonicalRunBase.clean_root()
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == ()
    assert prepared.replacement_plan.human_message_update.content == (
        "question saved before a crash"
    )
    assert checkpoint_history.before_turn_calls == []


async def test_prepare_edit_does_not_commit_when_prepared_run_construction_fails(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    checkpoint_history = _FakeCheckpointHistory()
    commit_events: list[str] = []

    async def record_commit(self: AsyncSession) -> None:
        del self
        commit_events.append("commit")

    def fail_for_edit(**kwargs: object) -> None:
        del kwargs
        raise RuntimeError("edit replacement plan failed")

    monkeypatch.setattr(AsyncSession, "commit", record_commit)
    monkeypatch.setattr(
        chat_run_service_module,
        "EditReplacementPlan",
        fail_for_edit,
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="edit replacement plan failed"):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=checkpoint_history),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_request(message="new question"),
            )

    assert checkpoint_history.before_turn_calls
    assert commit_events == []


async def test_prepare_edit_preserves_omitted_selection_in_human_update(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = _selection()
    expected_selection = _expected_selection(selection)
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="new question"),
        )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_update.metadata_json == {
        "selection": expected_selection
    }
    assert prepared.replacement_plan.human_message_update.content == "new question"


async def test_prepare_edit_clears_selection_in_human_update(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = _selection()
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="new question", selection=None),
        )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_update.metadata_json is None


async def test_prepare_edit_explicit_null_clears_malformed_stored_selection(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = _selection()
    malformed_metadata = _malformed_selection_metadata(selection)
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: malformed_metadata},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="new question", selection=None),
        )

    assert prepared.context["selection"] is None
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_update.metadata_json is None
    assert prepared.replacement_plan.generated_context_drafts == ()
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" not in prepared.agent_input["messages"][0].content


async def test_prepare_edit_omitted_selection_rejects_malformed_stored_selection(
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
        with pytest.raises(ChatSelectionMetadataInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_request(message="new question"),
            )

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]
    assert messages[0].metadata_json == malformed_metadata


async def test_prepare_edit_omitted_selection_preserves_legacy_empty_rects(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    legacy_selection = {
        "document_id": str(uuid4()),
        "text": "legacy selected text",
        "pages": [{"page_index": 0, "rects": []}],
    }
    _, thread_id = await app_factory.create_thread()
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": legacy_selection}},
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_request(message="new question"),
        )

    assert prepared.context["selection"] == legacy_selection
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.human_message_update.metadata_json == {
        "selection": legacy_selection
    }
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
