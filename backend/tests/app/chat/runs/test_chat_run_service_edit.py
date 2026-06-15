from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatEditError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import (
    ReplaySelectionKind,
    ReplaySelectionState,
    edited_message_metadata,
)
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatEditRequest


from tests.app.factories import AppTestFactory
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _fail_list_messages,
    _service_request,
)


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
        selection_state=ReplaySelectionState.omitted(),
        human_message=human_message,
    ) == {"other": "metadata", "selection": selection}
    assert (
        edited_message_metadata(
            selection_state=ReplaySelectionState.explicit_null(),
            human_message=human_message,
        )
        is None
    )
    assert edited_message_metadata(
        selection_state=ReplaySelectionState.explicit_selection(explicit_selection),
        human_message=human_message,
    ) == {"selection": explicit_selection}

    with pytest.raises(ValueError, match="explicit_null selection state cannot carry"):
        ReplaySelectionState(
            kind=ReplaySelectionKind.EXPLICIT_NULL,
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
                session, _service_request()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=ChatEditRequest(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        with pytest.raises(InvalidChatEditError) as exc_info:
            await ChatRunService(
                session, _service_request()
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=message_ids[0],
                payload=ChatEditRequest(message="old human"),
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
            _service_request(checkpoint_history),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.human_message_id == human_id
    assert prepared.turn_id is not None
    assert prepared.title_text == "new question"
    assert prepared.checkpoint_id == "cp-before-edit"
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (
        human_id,
        assistant_id,
    )
    assert prepared.replacement_plan.human_message_id == human_id
    assert prepared.replacement_plan.turn_id == prepared.turn_id
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert prepared.replacement_plan.update_human_message is not None
    assert prepared.replacement_plan.update_human_message.message_id == human_id
    assert prepared.replacement_plan.update_human_message.content == "new question"
    assert prepared.replacement_plan.update_human_message.metadata_json is None
    assert prepared.replacement_plan.update_human_message.turn_id == prepared.turn_id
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


async def test_prepare_edit_later_turn_does_not_rebuild_initial_prompt(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    (
        _first_human_id,
        _first_assistant_id,
        second_human_id,
        second_assistant_id,
    ) = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "old follow-up"),
            (ChatMessageRole.ai, "old follow-up answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=second_human_id,
            payload=ChatEditRequest(message="new follow-up"),
        )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (second_assistant_id,)
    assert len(prepared.agent_input["messages"]) == 1
    replacement = prepared.agent_input["messages"][0]
    assert isinstance(replacement, HumanMessage)
    assert replacement.content == "new follow-up"


async def test_prepare_edit_uses_targeted_queries_and_rebuilds_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question with context"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    page_context = {
        "document_id": str(uuid4()),
        "page_index": 2,
        "page_number": 3,
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {
                "projectDocumentIds": [],
                "initialCurrentPdfName": None,
                "initialCurrentPdfPage": None,
            }
        }
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<reading_position>Current visible page: 3</reading_position>",
                metadata_json={
                    "reading_position": {
                        "current_pdf_name": "paper.pdf",
                        "document_id": page_context["document_id"],
                    },
                    "current_pdf_page": page_context,
                },
                is_generated_context=True,
                context_event="reading_position",
                context_human_message_id=human_id,
            )
        )
        await session.commit()
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfPage"] == page_context
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.expected_tail_message_ids == (
        human_id,
        assistant_id,
    )
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "reading_position"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "Current visible page: 3" in prepared.agent_input["messages"][0].content


async def test_prepare_edit_rejects_missing_checkpoint_history(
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
    checkpoint_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(message="new question"),
            )

    assert exc_info.value.status_code == 409
    assert "checkpoint history" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]


async def test_prepare_edit_rejects_legacy_message_without_turn_id(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, _ = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "legacy question"),
            (ChatMessageRole.ai, "legacy answer"),
        ],
        with_turn_ids=False,
    )
    checkpoint_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        with pytest.raises(ChatTurnReplayUnavailableError) as exc_info:
            await ChatRunService(
                session,
                _service_request(checkpoint_history),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(message="updated legacy question"),
            )

    assert exc_info.value.status_code == 409
    assert "before turn tracking" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls == []


async def test_prepare_edit_selection_metadata_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }
    expected_selection = {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
    }

    _, preserved_thread_id = await app_factory.create_thread()
    preserved_human_id, preserved_assistant_id = await app_factory.seed_messages(
        preserved_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        preserved = await ChatRunService(
            session,
            _service_request(preserved_history),
        ).prepare_edit_for_streaming(
            thread_id=preserved_thread_id,
            human_message_id=preserved_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert preserved.context["selection"] == expected_selection
    assert preserved.replacement_plan is not None
    assert preserved.replacement_plan.update_human_message is not None
    assert preserved.replacement_plan.update_human_message.metadata_json == {
        "selection": expected_selection
    }
    assert len(preserved.replacement_plan.generated_context_drafts) == 1
    assert (
        preserved.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
    assert isinstance(preserved.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" in preserved.agent_input["messages"][0].content
    async with session_factory() as session:
        preserved_messages = await ChatRepository(session).list_messages(
            preserved_thread_id
        )
    assert preserved_messages[0].metadata_json == {"selection": selection}
    assert preserved_messages[0].content == "old question"
    assert preserved_messages[1].content == "old answer"

    _, cleared_thread_id = await app_factory.create_thread()
    cleared_human_id, cleared_assistant_id = await app_factory.seed_messages(
        cleared_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        cleared = await ChatRunService(
            session,
            _service_request(cleared_history),
        ).prepare_edit_for_streaming(
            thread_id=cleared_thread_id,
            human_message_id=cleared_human_id,
            payload=ChatEditRequest(message="new question", selection=None),
        )

    assert cleared.context["selection"] is None
    assert cleared.replacement_plan is not None
    assert cleared.replacement_plan.update_human_message is not None
    assert cleared.replacement_plan.update_human_message.metadata_json is None
    assert cleared.replacement_plan.generated_context_drafts == ()
    assert len(cleared.agent_input["messages"]) == 2
    assert isinstance(cleared.agent_input["messages"][0], SystemMessage)
    assert isinstance(cleared.agent_input["messages"][1], HumanMessage)
    async with session_factory() as session:
        cleared_messages = await ChatRepository(session).list_messages(
            cleared_thread_id
        )
    assert cleared_messages[0].metadata_json == {"selection": selection}
    assert cleared_messages[0].content == "old question"
    assert cleared_messages[1].content == "old answer"

    _, malformed_thread_id = await app_factory.create_thread()
    malformed_human_id, _malformed_assistant_id = await app_factory.seed_messages(
        malformed_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={
            0: {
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
        },
    )
    malformed_history = _FakeCheckpointHistory()

    async with session_factory() as session:
        malformed = await ChatRunService(
            session,
            _service_request(malformed_history),
        ).prepare_edit_for_streaming(
            thread_id=malformed_thread_id,
            human_message_id=malformed_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert malformed.context["selection"] is None
    assert malformed.replacement_plan is not None
    assert malformed.replacement_plan.update_human_message is not None
    assert malformed.replacement_plan.update_human_message.metadata_json is None
    assert malformed.replacement_plan.generated_context_drafts == ()
    assert isinstance(malformed.agent_input["messages"][0], SystemMessage)
    assert "<active_selection>" not in malformed.agent_input["messages"][0].content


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
            _service_request(_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.context["selection"] == legacy_selection
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.update_human_message is not None
    assert prepared.replacement_plan.update_human_message.metadata_json == {
        "selection": legacy_selection
    }
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "active_selection"
    )
