from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest
from tests.app.factories import AppTestFactory
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _REPLAY_OPERATIONS,
    _ReplayOperation,
    _expected_selection,
    _fail_list_messages,
    _service_request,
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


_REPLAY_SELECTION = {
    "document_id": "00000000-0000-4000-8000-000000000001",
    "text": "selected text",
    "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
}
_EXPECTED_REPLAY_SELECTION = _expected_selection(_REPLAY_SELECTION)
_VALID_SELECTION_METADATA = {"selection": _REPLAY_SELECTION}
_MALFORMED_SELECTION_METADATA = _malformed_selection_metadata(_REPLAY_SELECTION)


@dataclass(frozen=True)
class _SelectionReplayScenario:
    id: str
    original_metadata: dict
    edit_payload: ChatEditRequest
    rerun_payload: ChatRerunRequest
    expected_context_selection: dict | None
    expected_generated_context_events: tuple[str, ...]
    expected_active_selection_prompt: bool
    expected_agent_message_types: tuple[type, ...]
    expected_human_metadata: dict


_SELECTION_REPLAY_SCENARIOS = (
    _SelectionReplayScenario(
        id="preserve-omitted",
        original_metadata=_VALID_SELECTION_METADATA,
        edit_payload=ChatEditRequest(message="new question"),
        rerun_payload=ChatRerunRequest(),
        expected_context_selection=_EXPECTED_REPLAY_SELECTION,
        expected_generated_context_events=("active_selection",),
        expected_active_selection_prompt=True,
        expected_agent_message_types=(SystemMessage, HumanMessage),
        expected_human_metadata=_VALID_SELECTION_METADATA,
    ),
    _SelectionReplayScenario(
        id="clear-explicit-none",
        original_metadata=_VALID_SELECTION_METADATA,
        edit_payload=ChatEditRequest(message="new question", selection=None),
        rerun_payload=ChatRerunRequest(selection=None),
        expected_context_selection=None,
        expected_generated_context_events=(),
        expected_active_selection_prompt=False,
        expected_agent_message_types=(SystemMessage, HumanMessage),
        expected_human_metadata=_VALID_SELECTION_METADATA,
    ),
    _SelectionReplayScenario(
        id="ignore-malformed-metadata",
        original_metadata=_MALFORMED_SELECTION_METADATA,
        edit_payload=ChatEditRequest(message="new question"),
        rerun_payload=ChatRerunRequest(),
        expected_context_selection=None,
        expected_generated_context_events=(),
        expected_active_selection_prompt=False,
        expected_agent_message_types=(SystemMessage, HumanMessage),
        expected_human_metadata=_MALFORMED_SELECTION_METADATA,
    ),
)


@pytest.mark.parametrize(
    "operation",
    _REPLAY_OPERATIONS,
    ids=[operation.name for operation in _REPLAY_OPERATIONS],
)
async def test_prepare_replay_uses_targeted_queries_and_rebuilds_context(
    operation: _ReplayOperation,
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
        if operation.name == "edit":
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(message="new question"),
            )
        else:
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(),
            )

    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfPage"] == page_context
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "reading_position"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "Current visible page: 3" in prepared.agent_input["messages"][0].content


@pytest.mark.parametrize(
    "operation",
    _REPLAY_OPERATIONS,
    ids=[operation.name for operation in _REPLAY_OPERATIONS],
)
async def test_prepare_replay_later_turn_does_not_rebuild_initial_prompt(
    operation: _ReplayOperation,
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
        if operation.name == "edit":
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                human_message_id=second_human_id,
                payload=ChatEditRequest(message="new follow-up"),
            )
        else:
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                assistant_message_id=second_assistant_id,
                payload=ChatRerunRequest(),
            )

    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (second_assistant_id,)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)


async def test_prepare_edit_later_turn_replays_edited_human_payload(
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

    assert prepared.human_message_id == second_human_id
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (second_assistant_id,)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.id == str(second_human_id)
    assert replay_message.content == "new follow-up"


async def test_prepare_rerun_later_turn_replays_target_human_payload(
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
            (ChatMessageRole.human, "follow-up question"),
            (ChatMessageRole.ai, "follow-up answer"),
        ],
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            _service_request(_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=second_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == second_human_id
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.delete_message_ids == (second_assistant_id,)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.id == str(second_human_id)
    assert replay_message.content == "follow-up question"


@pytest.mark.parametrize(
    "operation",
    _REPLAY_OPERATIONS,
    ids=[operation.name for operation in _REPLAY_OPERATIONS],
)
async def test_prepare_replay_rejects_missing_checkpoint_history_without_mutation(
    operation: _ReplayOperation,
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
            if operation.name == "edit":
                await operation.prepare(
                    session,
                    checkpoint_history=checkpoint_history,
                    thread_id=thread_id,
                    human_message_id=human_id,
                    payload=ChatEditRequest(message="new question"),
                )
            else:
                await operation.prepare(
                    session,
                    checkpoint_history=checkpoint_history,
                    thread_id=thread_id,
                    assistant_message_id=assistant_id,
                    payload=ChatRerunRequest(),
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


@pytest.mark.parametrize(
    "operation",
    _REPLAY_OPERATIONS,
    ids=[operation.name for operation in _REPLAY_OPERATIONS],
)
async def test_prepare_replay_rejects_legacy_message_without_turn_id(
    operation: _ReplayOperation,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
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
            if operation.name == "edit":
                await operation.prepare(
                    session,
                    checkpoint_history=checkpoint_history,
                    thread_id=thread_id,
                    human_message_id=human_id,
                    payload=ChatEditRequest(message="updated legacy question"),
                )
            else:
                await operation.prepare(
                    session,
                    checkpoint_history=checkpoint_history,
                    thread_id=thread_id,
                    assistant_message_id=assistant_id,
                    payload=ChatRerunRequest(),
                )

    assert exc_info.value.status_code == 409
    assert "before turn tracking" in exc_info.value.detail
    assert checkpoint_history.before_turn_calls == []


@pytest.mark.parametrize(
    "operation",
    _REPLAY_OPERATIONS,
    ids=[operation.name for operation in _REPLAY_OPERATIONS],
)
@pytest.mark.parametrize(
    "scenario",
    _SELECTION_REPLAY_SCENARIOS,
    ids=[scenario.id for scenario in _SELECTION_REPLAY_SCENARIOS],
)
async def test_prepare_replay_selection_contract(
    operation: _ReplayOperation,
    scenario: _SelectionReplayScenario,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    original_metadata = deepcopy(scenario.original_metadata)
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: original_metadata},
    )

    async with session_factory() as session:
        if operation.name == "edit":
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                human_message_id=human_id,
                payload=scenario.edit_payload,
            )
        else:
            prepared = await operation.prepare(
                session,
                checkpoint_history=_FakeCheckpointHistory(),
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=scenario.rerun_payload,
            )

    assert prepared.context["selection"] == scenario.expected_context_selection
    assert prepared.replacement_plan is not None
    assert (
        tuple(
            draft.event for draft in prepared.replacement_plan.generated_context_drafts
        )
        == scenario.expected_generated_context_events
    )
    assert len(prepared.agent_input["messages"]) == len(
        scenario.expected_agent_message_types
    )
    for message, expected_type in zip(
        prepared.agent_input["messages"],
        scenario.expected_agent_message_types,
        strict=True,
    ):
        assert isinstance(message, expected_type)
    if scenario.expected_active_selection_prompt:
        assert "<active_selection>" in prepared.agent_input["messages"][0].content
    else:
        assert "<active_selection>" not in prepared.agent_input["messages"][0].content
    await _assert_original_messages(
        session_factory,
        thread_id=thread_id,
        expected_human_metadata=scenario.expected_human_metadata,
        expected_human_content="old question",
    )


async def _assert_original_messages(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    thread_id,
    expected_human_metadata: dict,
    expected_human_content: str,
) -> None:
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert messages[0].metadata_json == expected_human_metadata
    assert messages[0].content == expected_human_content
    assert messages[1].content == "old answer"
