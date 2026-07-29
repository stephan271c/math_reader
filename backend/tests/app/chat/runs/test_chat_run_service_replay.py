from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.selection_types import chat_selection_to_storage_v1
from app.chat.context.project_documents import (
    ProjectDocumentSnapshotLedgerInvalidError,
)
from app.chat.context.types import PdfChatContextBaseline
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import EditReplacementPlan
from app.chat.runs.commands import ChatEditCommand
from app.chat.runs.service import ChatRunService, PreparedChatRun
from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_command,
    checkpoint_history_dependency,
    workspace_command_fields,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _expected_selection,
)


_REPLAY_SELECTION = {
    "document_id": "00000000-0000-4000-8000-000000000001",
    "text": "selected text",
    "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
}
_EXPECTED_REPLAY_SELECTION = _expected_selection(_REPLAY_SELECTION)
_VALID_SELECTION_METADATA = {"selections": [_REPLAY_SELECTION]}


@dataclass(frozen=True)
class _SelectionReplayScenario:
    id: str
    original_metadata: dict
    edit_payload: ChatEditCommand
    expected_context_selections: list[dict]
    expected_generated_context_events: tuple[str, ...]
    expected_active_selections_prompt: bool
    expected_agent_message_types: tuple[type, ...]
    expected_human_metadata: dict


_SELECTION_REPLAY_SCENARIOS = (
    _SelectionReplayScenario(
        id="preserve-omitted",
        original_metadata=_VALID_SELECTION_METADATA,
        edit_payload=chat_edit_command(message="new question"),
        expected_context_selections=[_EXPECTED_REPLAY_SELECTION],
        expected_generated_context_events=("active_selections",),
        expected_active_selections_prompt=True,
        expected_agent_message_types=(SystemMessage, HumanMessage),
        expected_human_metadata=_VALID_SELECTION_METADATA,
    ),
)


async def test_prepare_edit_replays_historical_project_document_event_facts(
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
    )
    historical_snapshot = ProjectDocumentSnapshot(
        id=page_context["document_id"],
        title="Historical title.pdf",
        status="uploaded",
        checksum_sha256="historical-checksum",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )
    async with session_factory() as session:
        human = await session.get(ChatMessage, human_id)
        assert human is not None
        assert human.turn_id is not None
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        repository.set_thread_project_document_snapshot_ledger(
            thread,
            snapshots=(historical_snapshot,),
        )
        stored_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(ChatMessage.id == human_id)
        )
        assert isinstance(stored_turn_context, dict)
        human.turn_context_json = {
            **stored_turn_context,
            "selections": [_REPLAY_SELECTION],
            "project_documents_added": [
                {
                    "snapshot": historical_snapshot.to_metadata(),
                    "model_status": "fully_indexed",
                }
            ],
        }
        await session.commit()

    loaded_snapshots = []
    get_snapshot = ChatRepository.get_human_turn_context_snapshot

    async def record_snapshot(self: ChatRepository, **kwargs: Any):
        snapshot = await get_snapshot(self, **kwargs)
        loaded_snapshots.append(snapshot)
        return snapshot

    monkeypatch.setattr(
        ChatRepository,
        "get_human_turn_context_snapshot",
        record_snapshot,
    )

    async with session_factory() as session:
        prepared = await _prepare_replay(
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
        )

    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_added>" in context_message.content
    assert 'title="Historical title.pdf"' in context_message.content
    assert 'status="fully_indexed"' in context_message.content
    assert page_context["document_id"] in context_message.content
    assert "selected text" in context_message.content
    assert len(loaded_snapshots) == 1
    assert [selection.text for selection in loaded_snapshots[0].selections] == [
        "selected text"
    ]
    assert [
        event.snapshot.title for event in loaded_snapshots[0].project_documents_added
    ] == ["Historical title.pdf"]


async def test_prepare_edit_rebuilds_context_from_durable_turn_snapshot(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    (
        thread_id,
        human_id,
        assistant_id,
        page_context,
    ) = await _seed_thread_with_replay_reading_position(
        session_factory,
        app_factory,
    )
    async with session_factory() as session:
        prepared = await _prepare_replay(
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
            edit_payload=chat_edit_command(
                message="new question",
                **workspace_command_fields(
                    open_document_ids=(UUID(str(page_context["document_id"])),),
                    active_document_id=UUID(str(page_context["document_id"])),
                    page_by_document_id={UUID(str(page_context["document_id"])): 3},
                ),
            ),
        )

    _assert_replay_rebuilt_reading_position(
        prepared,
        page_context=page_context,
        assistant_id=assistant_id,
    )


async def test_prepare_edit_does_not_hydrate_persisted_reading_position(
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
    )

    async with session_factory() as session:
        prepared = await _prepare_replay(
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
        )

    assert prepared.context.current_pdf.to_metadata() == {
        "name": None,
        "document_id": None,
        "page": None,
    }
    assert isinstance(prepared.replacement_plan, EditReplacementPlan)
    assert prepared.replacement_plan.delete_message_ids == (assistant_id,)
    assert (
        "<reading_position>"
        not in prepared.replacement_plan.human_message_update.turn_context.frozen_model_context
    )


async def test_prepare_edit_rejects_present_baseline_without_snapshot_ledger(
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
    )
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        assert thread.metadata_json is not None
        metadata = dict(thread.metadata_json)
        del metadata["project_document_snapshot_ledger"]
        thread.metadata_json = metadata
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            ProjectDocumentSnapshotLedgerInvalidError,
            match=r"snapshot ledger is missing\.$",
        ):
            await _prepare_replay(
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
            )


async def test_prepare_edit_later_turn_does_not_rebuild_initial_prompt(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    thread_id, second_human_id, second_assistant_id = await _seed_later_turn_messages(
        app_factory,
        second_human_content="old follow-up",
    )

    async with session_factory() as session:
        prepared = await _prepare_replay(
            session=session,
            thread_id=thread_id,
            human_id=second_human_id,
            assistant_id=second_assistant_id,
            edit_payload=chat_edit_command(message="new follow-up"),
        )

    _assert_later_turn_replay_without_initial_prompt(
        prepared,
        second_assistant_id=second_assistant_id,
    )


async def test_prepare_edit_later_turn_preserves_prior_human_reading_position(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    thread_id, second_human_id, second_assistant_id = await _seed_later_turn_messages(
        app_factory,
        second_human_content="old follow-up",
    )
    prior_reading = CurrentPdfContext(
        name="Prior.pdf",
        document_id=str(uuid4()),
    )
    target_reading = CurrentPdfContext(
        name="Target.pdf",
        document_id=str(uuid4()),
    )
    async with session_factory() as session:
        messages = await list_persisted_chat_messages(
            session,
            thread_id,
            include_turn_context=True,
        )
        human_messages = [
            message for message in messages if message.role == ChatMessageRole.human
        ]
        assert len(human_messages) == 2
        first_human, target_human = human_messages
        assert target_human.id == second_human_id
        assert isinstance(first_human.turn_context_json, dict)
        assert isinstance(target_human.turn_context_json, dict)
        first_human.turn_context_json = {
            **first_human.turn_context_json,
            "last_announced_reading_position": prior_reading.to_metadata(),
        }
        target_human.turn_context_json = {
            **target_human.turn_context_json,
            "last_announced_reading_position": target_reading.to_metadata(),
        }
        await session.commit()

    async with session_factory() as session:
        prepared = await _prepare_replay(
            session=session,
            thread_id=thread_id,
            human_id=second_human_id,
            assistant_id=second_assistant_id,
        )

    assert isinstance(prepared.replacement_plan, EditReplacementPlan)
    replacement_snapshot = prepared.replacement_plan.human_message_update.turn_context
    assert replacement_snapshot.last_announced_reading_position == prior_reading
    assert replacement_snapshot.last_announced_reading_position != target_reading


async def test_prepare_edit_persists_workspace_without_parallel_current_pdf_state(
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
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(
                message="new question",
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                ),
            ),
        )
        await session.commit()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert "current_pdf_state" not in thread.metadata_json
    assert prepared.context.current_pdf.to_metadata() == {
        "name": "Scoped document",
        "document_id": str(document_id),
        "page": None,
    }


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
            payload=chat_edit_command(message="new follow-up"),
        )

    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, second_assistant_id)
    assert len(prepared.agent_input["messages"]) == 1
    replay_message = prepared.agent_input["messages"][0]
    assert isinstance(replay_message, HumanMessage)
    assert replay_message.id == str(second_human_id)
    assert replay_message.content == "new follow-up"


async def test_prepare_edit_rejects_missing_checkpoint_history_without_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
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


async def test_prepare_edit_rejects_legacy_message_without_turn_id(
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
                session=session,
                thread_id=thread_id,
                human_id=human_id,
                assistant_id=assistant_id,
                edit_payload=chat_edit_command(message="updated legacy question"),
                checkpoint_history=checkpoint_history,
            )

    _assert_legacy_message_error(exc_info.value, checkpoint_history)


@pytest.mark.parametrize(
    "scenario",
    _SELECTION_REPLAY_SCENARIOS,
    ids=[scenario.id for scenario in _SELECTION_REPLAY_SCENARIOS],
)
async def test_prepare_edit_selection_contract(
    scenario: _SelectionReplayScenario,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    document_b_id = await app_factory.add_project_document(
        project_id,
        title="Document B",
        with_ocr=False,
    )
    original_metadata = deepcopy(scenario.original_metadata)
    original_metadata["selections"][0]["document_id"] = str(document_id)
    original_metadata["selections"][0]["document_title"] = "Captured A"
    second_selection = {
        **deepcopy(original_metadata["selections"][0]),
        "document_id": str(document_b_id),
        "document_title": "Captured B",
        "text": "second selected text",
    }
    original_metadata["selections"].append(second_selection)
    scenario = replace(
        scenario,
        expected_context_selections=[
            {
                **scenario.expected_context_selections[0],
                "document_id": str(document_id),
                "document_title": "Captured A",
            },
            {
                **_expected_selection(second_selection),
                "document_title": "Captured B",
                "text": "second selected text",
            },
        ],
        expected_human_metadata=deepcopy(original_metadata),
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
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
            session=session,
            thread_id=thread_id,
            human_id=human_id,
            assistant_id=assistant_id,
            edit_payload=scenario.edit_payload,
        )

    _assert_selection_contract(prepared, scenario)
    await _assert_original_messages(
        session_factory,
        thread_id=thread_id,
        expected_human_metadata=scenario.expected_human_metadata,
        expected_human_content="old question",
    )


async def _seed_thread_with_replay_reading_position(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> tuple[UUID, UUID, UUID, dict[str, Any]]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Scoped document"
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question with context"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    page_context = {"document_id": str(document_id), "page_index": 2}
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        human_message = await session.get(ChatMessage, human_id)
        assert human_message is not None
        assert human_message.turn_id is not None
        repository = ChatRepository(session)
        repository.set_thread_context_baseline(
            thread,
            baseline=PdfChatContextBaseline(
                schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
                project_document_snapshots=(),
                initial_current_pdf=CurrentPdfContext(),
            ),
        )
        repository.set_thread_project_document_snapshot_ledger(
            thread,
            snapshots=(),
        )
        stored_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(ChatMessage.id == human_id)
        )
        assert isinstance(stored_turn_context, dict)
        reading_position = {
            "name": "Scoped document",
            "document_id": page_context["document_id"],
            "page": {
                "page_index": page_context["page_index"],
                "markdown_window": None,
            },
        }
        human_message.turn_context_json = {
            **stored_turn_context,
            "frozen_model_context": (
                "<reading_position>Current visible page: 3</reading_position>"
            ),
            "emitted_reading_position": reading_position,
            "last_announced_reading_position": reading_position,
        }
        await session.commit()
    return thread_id, human_id, assistant_id, page_context


async def _prepare_replay(
    *,
    session: AsyncSession,
    thread_id: UUID,
    human_id: UUID,
    assistant_id: UUID,
    edit_payload: ChatEditCommand | None = None,
    checkpoint_history: _FakeCheckpointHistory | None = None,
) -> PreparedChatRun:
    service = ChatRunService(
        session,
        checkpoint_history_dependency(
            checkpoint_history=checkpoint_history or _FakeCheckpointHistory()
        ),
    )
    del assistant_id
    return await service.prepare_edit_for_streaming(
        thread_id=thread_id,
        human_message_id=human_id,
        payload=edit_payload or chat_edit_command(message="new question"),
    )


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
    assert prepared.context.current_pdf.to_metadata() == {
        "name": "Scoped document",
        "document_id": page_context["document_id"],
        "page": {
            "page_index": page_context["page_index"],
            "markdown_window": None,
        },
    }
    assert prepared.replacement_plan is not None
    _assert_replacement_deletes(prepared, assistant_id)
    assert (
        "<reading_position>"
        in prepared.replacement_plan.human_message_update.turn_context.frozen_model_context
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
    assert prepared.replacement_plan is not None
    assert [
        chat_selection_to_storage_v1(selection)
        for selection in prepared.replacement_plan.human_message_update.resolved_selections.selections
    ] == scenario.expected_context_selections
    frozen = (
        prepared.replacement_plan.human_message_update.turn_context.frozen_model_context
    )
    assert ("<active_selections" in frozen) is bool(
        scenario.expected_generated_context_events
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
    if scenario.expected_active_selections_prompt:
        assert "<active_selections" in prepared.agent_input["messages"][0].content
    else:
        assert "<active_selections" not in prepared.agent_input["messages"][0].content


async def _assert_thread_messages(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    thread_id: UUID,
    expected_messages: list[tuple[UUID, ChatMessageRole, str]],
) -> None:
    async with session_factory() as session:
        messages = await list_persisted_chat_messages(session, thread_id)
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
        messages = await list_persisted_chat_messages(session, thread_id)
    assert messages[0].metadata_json == expected_human_metadata
    assert messages[0].content == expected_human_content
    assert messages[1].content == "old answer"
