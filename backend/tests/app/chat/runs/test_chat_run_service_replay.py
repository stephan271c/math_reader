from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
)
from app.chat.context.generated_records import GeneratedContextInvariantError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import ChatSelectionMetadataInvalidError
from app.chat.runs.replacement import EditReplacementPlan, RerunReplacementPlan
from app.chat.runs.service import ChatRunService, PreparedChatRun
from app.chat.schemas import ChatEditRequest, ChatRerunRequest
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import checkpoint_history_dependency
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _expected_selection,
    _fail_list_messages,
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
)


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_uses_targeted_queries_and_rebuilds_context(
    mode: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        thread_id,
        human_id,
        assistant_id,
        page_context,
    ) = await _seed_thread_with_replay_reading_position(
        session_factory,
        app_factory,
        failed_attempt_reading_position_metadata={
            "reading_position": "bad",
            "current_pdf_page": None,
        },
    )
    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)

    async with session_factory() as session:
        prepared = await _prepare_replay(
            mode,
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
        )

    _assert_replay_rebuilt_reading_position(
        prepared,
        page_context=page_context,
        assistant_id=assistant_id,
    )


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_rejects_malformed_persisted_reading_position(
    mode: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    (
        thread_id,
        human_id,
        assistant_id,
        _page_context,
    ) = await _seed_thread_with_replay_reading_position(
        session_factory,
        app_factory,
        reading_position_metadata={
            "reading_position": "bad",
            "current_pdf_page": None,
        },
    )

    async with session_factory() as session:
        with pytest.raises(
            GeneratedContextInvariantError,
            match="metadata is malformed",
        ):
            await _prepare_replay(
                mode,
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
            )


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_later_turn_does_not_rebuild_initial_prompt(
    mode: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    thread_id, second_human_id, second_assistant_id = await _seed_later_turn_messages(
        app_factory,
        second_human_content="old follow-up",
    )

    async with session_factory() as session:
        prepared = await _prepare_replay(
            mode,
            session=session,
            thread_id=thread_id,
            human_id=second_human_id,
            assistant_id=second_assistant_id,
            edit_payload=ChatEditRequest(message="new follow-up"),
        )

    _assert_later_turn_replay_without_initial_prompt(
        prepared,
        second_assistant_id=second_assistant_id,
    )


@pytest.mark.parametrize("path", ["rerun", "edit"])
async def test_prepare_replay_commits_current_pdf_state_before_streaming(
    path: str,
    monkeypatch: pytest.MonkeyPatch,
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
    current_pdf_updates: list[tuple[str | None, str | None]] = []
    original_set_current_pdf = ChatRepository.set_thread_current_pdf_state_if_changed

    def track_set_current_pdf(
        self: ChatRepository,
        thread,
        *,
        current_pdf,
    ):
        current_pdf_updates.append((current_pdf.name, current_pdf.document_id))
        return original_set_current_pdf(
            self,
            thread,
            current_pdf=current_pdf,
        )

    monkeypatch.setattr(
        ChatRepository,
        "set_thread_current_pdf_state_if_changed",
        track_set_current_pdf,
    )

    if path == "rerun":
        async with session_factory() as session:
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_rerun_for_streaming(
                thread_id=thread_id,
                assistant_message_id=assistant_id,
                payload=ChatRerunRequest(
                    currentPdfName="paper.pdf",
                    currentPdfDocumentId=str(document_id),
                ),
            )
            await session.commit()
    else:
        async with session_factory() as session:
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=ChatEditRequest(
                    message="new question",
                    currentPdfName="paper.pdf",
                    currentPdfDocumentId=str(document_id),
                ),
            )
            await session.commit()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == {
        "name": "paper.pdf",
        "document_id": str(document_id),
        "page": None,
    }
    assert current_pdf_updates == [("paper.pdf", str(document_id))]


async def test_prepare_edit_later_turn_replays_edited_human_payload(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    thread_id, second_human_id, second_assistant_id = await _seed_later_turn_messages(
        app_factory,
        second_human_content="old follow-up",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=second_human_id,
            payload=ChatEditRequest(message="new follow-up"),
        )

    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, second_assistant_id)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.id == str(second_human_id)
    assert replay_message.content == "new follow-up"


async def test_prepare_rerun_later_turn_replays_target_human_payload(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    thread_id, second_human_id, second_assistant_id = await _seed_later_turn_messages(
        app_factory,
        second_human_content="follow-up question",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=second_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, second_assistant_id)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.id == str(second_human_id)
    assert replay_message.content == "follow-up question"


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_rejects_missing_checkpoint_history_without_mutation(
    mode: str,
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
    checkpoint_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError) as exc_info:
            await _prepare_replay(
                mode,
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
                checkpoint_history=checkpoint_history,
            )

    _assert_missing_checkpoint_error(exc_info.value, checkpoint_history)
    await _assert_thread_messages(
        session_factory,
        thread_id=thread_id,
        expected_messages=[
            (first_human_id, ChatMessageRole.human, "first question"),
            (first_assistant_id, ChatMessageRole.ai, "first answer"),
            (human_id, ChatMessageRole.human, "old question"),
            (assistant_id, ChatMessageRole.ai, "old answer"),
        ],
    )


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_rejects_legacy_message_without_turn_id(
    mode: str,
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
            await _prepare_replay(
                mode,
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
                edit_payload=ChatEditRequest(message="updated legacy question"),
                checkpoint_history=checkpoint_history,
            )

    _assert_legacy_message_error(exc_info.value, checkpoint_history)


@pytest.mark.parametrize(
    "scenario",
    _SELECTION_REPLAY_SCENARIOS,
    ids=[scenario.id for scenario in _SELECTION_REPLAY_SCENARIOS],
)
@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_selection_contract(
    mode: str,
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
        prepared = await _prepare_replay(
            mode,
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
            edit_payload=scenario.edit_payload,
            rerun_payload=scenario.rerun_payload,
        )

    _assert_selection_contract(prepared, scenario)
    await _assert_original_messages(
        session_factory,
        thread_id=thread_id,
        expected_human_metadata=scenario.expected_human_metadata,
        expected_human_content="old question",
    )


@pytest.mark.parametrize("mode", ["edit", "rerun"])
async def test_prepare_replay_omitted_selection_rejects_malformed_metadata(
    mode: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    original_metadata = deepcopy(_MALFORMED_SELECTION_METADATA)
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
        with pytest.raises(ChatSelectionMetadataInvalidError):
            await _prepare_replay(
                mode,
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
            )

    await _assert_original_messages(
        session_factory,
        thread_id=thread_id,
        expected_human_metadata=original_metadata,
        expected_human_content="old question",
    )
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [message.id for message in messages] == [human_id, assistant_id]


async def test_prepare_edit_explicit_null_clears_malformed_selection_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    original_metadata = deepcopy(_MALFORMED_SELECTION_METADATA)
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
        prepared = await _prepare_replay(
            "edit",
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
            edit_payload=ChatEditRequest(message="new question", selection=None),
        )

    assert prepared.context["selection"] is None
    assert prepared.replacement_plan is not None
    assert prepared.replacement_plan.generated_context_drafts == ()
    assert "<active_selection>" not in prepared.agent_input["messages"][0].content


async def _seed_thread_with_replay_reading_position(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    *,
    reading_position_metadata: dict[str, Any] | None = None,
    failed_attempt_reading_position_metadata: dict[str, Any] | None = None,
) -> tuple[UUID, UUID, UUID, dict[str, Any]]:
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
        human_message = await session.get(ChatMessage, human_id)
        assert human_message is not None
        assert human_message.turn_id is not None
        source_turn_id = UUID(str(human_message.turn_id))
        thread.metadata_json = {
            "context_baseline": {
                "schemaVersion": 1,
                "projectDocuments": {
                    "total_count": 0,
                    "rendered_count": 0,
                    "truncated": False,
                    "items": [],
                },
                "projectDocumentSnapshots": [],
                "initialCurrentPdfName": None,
                "initialCurrentPdfDocumentId": None,
                "initialCurrentPdfPage": None,
            }
        }
        context_messages = [
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<reading_position>Current visible page: 3</reading_position>",
                metadata_json=reading_position_metadata
                or {
                    "reading_position": {
                        "current_pdf_name": "paper.pdf",
                        "document_id": page_context["document_id"],
                    },
                    "current_pdf_page": page_context,
                },
                turn_id=source_turn_id,
                is_generated_context=True,
                context_event="reading_position",
                context_human_message_id=human_id,
            )
        ]
        if failed_attempt_reading_position_metadata is not None:
            context_messages.append(
                ChatMessage(
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="failed-attempt reading position",
                    metadata_json=failed_attempt_reading_position_metadata,
                    turn_id=uuid4(),
                    is_generated_context=True,
                    context_event="reading_position",
                    context_human_message_id=human_id,
                )
            )
        session.add_all(context_messages)
        await session.commit()
    return thread_id, human_id, assistant_id, page_context


async def _prepare_replay(
    mode: str,
    *,
    session: AsyncSession,
    thread_id: UUID,
    human_id: UUID,
    assistant_id: UUID,
    edit_payload: ChatEditRequest | None = None,
    rerun_payload: ChatRerunRequest | None = None,
    checkpoint_history: _FakeCheckpointHistory | None = None,
) -> PreparedChatRun:
    service = ChatRunService(
        session,
        checkpoint_history_dependency(
            checkpoint_history=checkpoint_history or _FakeCheckpointHistory()
        ),
    )
    if mode == "edit":
        return await service.prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=edit_payload or ChatEditRequest(message="new question"),
        )
    if mode == "rerun":
        return await service.prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=rerun_payload or ChatRerunRequest(),
        )
    raise ValueError(f"Unknown replay mode: {mode}")


async def _seed_later_turn_messages(
    app_factory: AppTestFactory,
    *,
    second_human_content: str,
) -> tuple[UUID, UUID, UUID]:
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
            (ChatMessageRole.human, second_human_content),
            (ChatMessageRole.ai, "old follow-up answer"),
        ],
    )
    return thread_id, second_human_id, second_assistant_id


def _assert_replay_rebuilt_reading_position(
    prepared: PreparedChatRun,
    *,
    page_context: dict[str, Any],
    assistant_id: UUID,
) -> None:
    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfPage"] == page_context
    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, assistant_id)
    assert len(prepared.replacement_plan.generated_context_drafts) == 1
    assert (
        prepared.replacement_plan.generated_context_drafts[0].event
        == "reading_position"
    )
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "Current visible page: 3" in prepared.agent_input["messages"][0].content


def _assert_later_turn_replay_without_initial_prompt(
    prepared: PreparedChatRun,
    *,
    second_assistant_id: UUID,
) -> None:
    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, second_assistant_id)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)


def _assert_replacement_deletes(
    prepared: PreparedChatRun,
    assistant_message_id: UUID,
) -> None:
    plan = prepared.replacement_plan
    assert plan is not None
    if isinstance(plan, RerunReplacementPlan):
        assert plan.assistant_message_id == assistant_message_id
    else:
        assert isinstance(plan, EditReplacementPlan)
        assert plan.delete_message_ids == (assistant_message_id,)


def _assert_missing_checkpoint_error(
    error: ChatCheckpointUnavailableError,
    checkpoint_history: _FakeCheckpointHistory,
) -> None:
    assert error.status_code == 409
    assert "checkpoint history" in error.detail
    assert checkpoint_history.before_turn_calls


def _assert_legacy_message_error(
    error: ChatTurnReplayUnavailableError,
    checkpoint_history: _FakeCheckpointHistory,
) -> None:
    assert error.status_code == 409
    assert "before turn tracking" in error.detail
    assert checkpoint_history.before_turn_calls == []


def _assert_selection_contract(
    prepared: PreparedChatRun,
    scenario: _SelectionReplayScenario,
) -> None:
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


async def _assert_thread_messages(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    thread_id: UUID,
    expected_messages: list[tuple[UUID, ChatMessageRole, str]],
) -> None:
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == (
        expected_messages
    )


async def _assert_original_messages(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    thread_id: UUID,
    expected_human_metadata: dict,
    expected_human_content: str,
) -> None:
    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert messages[0].metadata_json == expected_human_metadata
    assert messages[0].content == expected_human_content
    assert messages[1].content == "old answer"
