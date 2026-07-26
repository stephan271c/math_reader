from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.repository as chat_repository_module
import app.chat.runs.message_metadata as message_metadata_module
import app.chat.runs.service as chat_run_service_module
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatSelectionContextInvalidError,
    ChatWorkspaceStateInvalidError,
    InvalidChatEditError,
)
from app.documents.models import DocumentChatAnchor
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import (
    ChatSelectionsMetadataInvalidError,
    resolve_edit_selections,
    stored_message_selections,
)
from app.chat.context.selection_types import (
    MAX_SELECTION_COUNT,
    MAX_SELECTION_TEXT_CHARS,
    ChatSelectionSnapshot,
)
from app.chat.runs.service import CanonicalRunBase, ChatRunService
from app.chat.runs.commands import ExplicitEditSelections, OmittedEditSelections
from app.chat.runs.replacement import apply_replacement_plan
from app.chat.schemas import ActiveSelectionRequest, ChatStreamRequest
from app.projects.models import ProjectDocument
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot

from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_edit_command,
    chat_workspace_input,
    checkpoint_history_dependency,
    empty_workspace_state_payload,
    selection_requests,
)
from tests.app.chat_run_service_helpers import (
    _FakeCheckpointHistory,
    _expected_selection,
    _selection,
)
from tests.app.chat_selection_helpers import admitted_chat_selection


def _malformed_selection_metadata(selection: dict) -> dict:
    return {
        "selections": [
            {
                **selection,
                "selection_expansion": {
                    "original_offsets": {"start": 0, "end": 1},
                    "expanded_offsets": {"start": 0, "end": 2},
                    "threshold": 0.5,
                    "expanded_statement_indices": [False],
                },
            }
        ]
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
def test_public_edit_request_rejects_invalid_selection_collection_member(
    pages: list[dict[str, object]],
) -> None:
    thread_id = str(uuid4())
    with pytest.raises(ValidationError):
        ChatStreamRequest.model_validate(
            {
                "id": thread_id,
                "trigger": "submit-message",
                "message": {
                    "id": str(uuid4()),
                    "role": "user",
                    "parts": [{"type": "text", "text": "updated question"}],
                },
                "action": {
                    "type": "edit",
                    "targetMessageId": str(uuid4()),
                },
                "workspaceState": empty_workspace_state_payload(),
                "selections": [
                    {
                        "document_id": str(uuid4()),
                        "text": "selected text",
                        "pages": pages,
                    }
                ],
            }
        )


def test_explicit_edit_selection_intent_is_immutable_and_distinct_from_omission() -> (
    None
):
    [selection] = selection_requests(
        {
            "document_id": str(uuid4()),
            "text": "selected text",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
        }
    )

    source = [selection]
    explicit = ExplicitEditSelections(source)

    source.clear()

    assert explicit.selections == (selection,)
    assert isinstance(explicit.selections, tuple)
    assert not isinstance(explicit, OmittedEditSelections)
    assert ExplicitEditSelections([]).selections == ()


def test_edit_selection_intent_resolves_once_without_serializing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection_metadata = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
            }
        ],
    }
    explicit_selection_metadata = {
        "document_id": str(uuid4()),
        "text": "replacement selected text",
        "pages": [
            {
                "page_index": 1,
                "rects": [{"x0": 1, "y0": 1, "x1": 2, "y1": 2}],
            }
        ],
    }
    selection = admitted_chat_selection(selection_metadata)
    explicit_selection = admitted_chat_selection(explicit_selection_metadata)
    human_message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="old question",
        metadata_json={"selections": [selection.to_metadata()], "other": "metadata"},
    )
    hydration_payloads: list[object] = []
    serialized_collections: list[object] = []
    hydrate = message_metadata_module.hydrate_chat_selection_snapshots
    serialize = message_metadata_module.chat_selection_snapshots_to_metadata

    def count_hydration(value: object, **kwargs: Any):
        hydration_payloads.append(value)
        return hydrate(value, **kwargs)

    def record_serialized_collection(
        selections: Sequence[ChatSelectionSnapshot],
    ):
        serialized_collections.append(selections)
        return serialize(selections)

    monkeypatch.setattr(
        message_metadata_module,
        "hydrate_chat_selection_snapshots",
        count_hydration,
    )
    monkeypatch.setattr(
        message_metadata_module,
        "chat_selection_snapshots_to_metadata",
        record_serialized_collection,
    )

    omitted = resolve_edit_selections(
        selection_intent=OmittedEditSelections(),
        human_message=human_message,
    )
    explicit_empty = resolve_edit_selections(
        selection_intent=ExplicitEditSelections([]),
        human_message=human_message,
    )
    explicit = resolve_edit_selections(
        selection_intent=ExplicitEditSelections([explicit_selection]),
        human_message=human_message,
    )

    assert omitted.selections == (selection,)
    assert omitted.selection_was_explicit is False
    assert explicit_empty.selections == ()
    assert explicit_empty.selection_was_explicit is True
    assert explicit.selections == (explicit_selection,)
    assert explicit.selection_was_explicit is True
    assert hydration_payloads == [[selection.to_metadata()]]
    assert serialized_collections == []


@pytest.mark.parametrize(
    "metadata_json",
    [None, {}, {"other": "metadata"}],
)
def test_stored_message_selections_returns_empty_when_selection_absent(
    metadata_json: dict[str, Any] | None,
) -> None:
    message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="question",
        metadata_json=metadata_json,
    )

    assert stored_message_selections(message) == []


def test_selection_metadata_helpers_reject_present_non_object_with_identity() -> None:
    selection = admitted_chat_selection(_selection())
    message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="question",
        metadata_json=None,
    )
    message.metadata_json = cast(Any, ["not", "an", "object"])

    operations = (
        lambda: stored_message_selections(message),
        lambda: resolve_edit_selections(
            selection_intent=OmittedEditSelections(),
            human_message=message,
        ),
        lambda: resolve_edit_selections(
            selection_intent=ExplicitEditSelections([]),
            human_message=message,
        ),
        lambda: resolve_edit_selections(
            selection_intent=ExplicitEditSelections([selection]),
            human_message=message,
        ),
    )

    for operation in operations:
        with pytest.raises(ChatSelectionsMetadataInvalidError) as exc_info:
            operation()
        assert str(message.id) in str(exc_info.value)


@pytest.mark.parametrize(
    "selections",
    [
        [
            {
                "document_id": str(uuid4()),
                "text": "x",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
            }
            for index in range(MAX_SELECTION_COUNT + 1)
        ],
        [
            {
                "document_id": str(uuid4()),
                "text": "x" * (MAX_SELECTION_TEXT_CHARS + 1),
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                    }
                ],
            }
        ],
    ],
    ids=["count-over-limit", "selection-text-over-limit"],
)
def test_stored_human_selection_collection_hydrates_historical_limit_violations(
    selections: list[dict],
) -> None:
    message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="question",
        metadata_json={"selections": selections},
    )

    snapshots = stored_message_selections(message)

    assert len(snapshots) == len(selections)
    assert [snapshot.text for snapshot in snapshots] == [
        selection["text"] for selection in selections
    ]


@pytest.mark.parametrize(
    "location_key",
    ["markdown_location", "proof_markdown_location"],
)
def test_stored_human_selection_collection_hydrates_later_partial_markdown_location(
    location_key: str,
) -> None:
    historical_selection = {
        **_selection(),
        "statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                location_key: {
                    "start_line": 1,
                    "end_line": 2,
                    "start_offset": 0,
                },
            }
        ],
    }
    message = ChatMessage(
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="question",
        metadata_json={"selections": [_selection(), historical_selection]},
    )

    snapshots = stored_message_selections(message)

    assert len(snapshots) == 2
    assert snapshots[1].statements is not None
    location = getattr(snapshots[1].statements[0], location_key)
    assert location is not None
    assert location.start_line == 1
    assert location.end_line == 2
    assert location.start_offset == 0
    assert location.end_offset is None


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
                payload=chat_edit_command(message="wrong role"),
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
                payload=chat_edit_command(message="old human"),
            )
    assert exc_info.value.status_code == 409
    assert "latest user message" in exc_info.value.detail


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
                    session, checkpoint_history_dependency()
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
            payload=chat_edit_command(message="new question"),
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
    assert (
        prepared.replacement_plan.human_message_update.resolved_selections.selections
        == ()
    )
    assert (
        prepared.replacement_plan.human_message_update.resolved_selections.selection_was_explicit
        is False
    )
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
    resolve_replay_turn_context = chat_run_service_module._resolve_replay_turn_context

    def count_workspace_admission(**kwargs: Any):
        workspace_state = workspace_state_from_input(**kwargs)
        workspace_admissions.append(workspace_state)
        return workspace_state

    async def record_context_workspace(**kwargs: Any):
        context_workspace_states.append(kwargs["workspace_state"])
        return await resolve_replay_turn_context(**kwargs)

    monkeypatch.setattr(
        chat_repository_module,
        "workspace_state_from_input",
        count_workspace_admission,
    )
    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_replay_turn_context",
        record_context_workspace,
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
            payload=chat_edit_command(
                message="new question",
                workspace_state=chat_workspace_input(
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
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 6}
    assert len(workspace_admissions) == 1
    assert context_workspace_states == [workspace_admissions[0]]
    assert context_workspace_states[0] is workspace_admissions[0]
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
                payload=chat_edit_command(
                    message="new question",
                    workspace_state=chat_workspace_input(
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
        messages = await repository.list_messages(thread_id)

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert [message.content for message in messages] == ["old question", "old answer"]


@pytest.mark.parametrize(
    "intent_kind",
    ["omitted", "explicit-empty", "explicit-non-empty"],
)
async def test_prepare_edit_admits_each_explicit_selection_intent_once(
    intent_kind: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selections": [_selection(document_id)]}},
    )
    ordered_requests = selection_requests(
        {**_selection(document_id), "text": "first request"},
        {**_selection(document_id), "text": "second request"},
    )
    selection_intent = (
        OmittedEditSelections()
        if intent_kind == "omitted"
        else ExplicitEditSelections(
            () if intent_kind == "explicit-empty" else ordered_requests
        )
    )
    admission_calls: list[tuple[ActiveSelectionRequest, ...]] = []
    hydration_payloads: list[object] = []
    catalog_calls: list[UUID] = []
    membership_calls: list[UUID] = []
    initial_thread_loads: list[UUID] = []
    thread_reloads: list[UUID] = []
    admit_chat_selections = chat_run_service_module.admit_chat_selections
    hydrate_chat_selection_snapshots = (
        message_metadata_module.hydrate_chat_selection_snapshots
    )
    list_document_snapshots = ProjectsRepository.list_document_snapshots
    list_project_document_ids = ProjectsRepository.list_project_document_ids
    get_thread_basic = ChatRepository.get_thread_basic
    reload_thread_for_metadata_mutation = (
        ChatRepository.reload_thread_for_metadata_mutation
    )

    async def record_admission(**kwargs: Any):
        admission_calls.append(tuple(kwargs["requests"]))
        return await admit_chat_selections(**kwargs)

    def record_hydration(value: object, **kwargs: Any):
        hydration_payloads.append(value)
        return hydrate_chat_selection_snapshots(value, **kwargs)

    async def count_catalog_query(
        self: ProjectsRepository,
        queried_project_id: UUID,
    ) -> list[ProjectDocumentSnapshot]:
        catalog_calls.append(queried_project_id)
        return await list_document_snapshots(self, queried_project_id)

    async def count_membership_query(
        self: ProjectsRepository,
        queried_project_id: UUID,
    ) -> list[UUID]:
        membership_calls.append(queried_project_id)
        return await list_project_document_ids(self, queried_project_id)

    async def count_initial_thread_load(
        self: ChatRepository,
        loaded_thread_id: UUID,
    ) -> ChatThread | None:
        initial_thread_loads.append(loaded_thread_id)
        return await get_thread_basic(self, loaded_thread_id)

    async def count_thread_reload(
        self: ChatRepository,
        loaded_thread_id: UUID,
        *,
        project_id: UUID | None = None,
    ) -> ChatThread:
        thread_reloads.append(loaded_thread_id)
        return await reload_thread_for_metadata_mutation(
            self,
            loaded_thread_id,
            project_id=project_id,
        )

    monkeypatch.setattr(
        chat_run_service_module,
        "admit_chat_selections",
        record_admission,
    )
    monkeypatch.setattr(
        message_metadata_module,
        "hydrate_chat_selection_snapshots",
        record_hydration,
    )
    monkeypatch.setattr(
        ProjectsRepository,
        "list_document_snapshots",
        count_catalog_query,
    )
    monkeypatch.setattr(
        ProjectsRepository,
        "list_project_document_ids",
        count_membership_query,
    )
    monkeypatch.setattr(ChatRepository, "get_thread_basic", count_initial_thread_load)
    monkeypatch.setattr(
        ChatRepository,
        "reload_thread_for_metadata_mutation",
        count_thread_reload,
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
                selection_intent=selection_intent,
            ),
        )

    assert prepared.replacement_plan is not None
    assert admission_calls == (
        []
        if intent_kind == "omitted"
        else [() if intent_kind == "explicit-empty" else ordered_requests]
    )
    assert hydration_payloads == (
        [[_selection(document_id)]] if intent_kind == "omitted" else []
    )
    assert catalog_calls == [project_id]
    assert membership_calls == []
    assert initial_thread_loads == [thread_id]
    assert thread_reloads == []


@pytest.mark.parametrize("invalid_later_kind", ["foreign", "unknown"])
async def test_edit_rejects_invalid_later_selection_without_side_effects(
    invalid_later_kind: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    if invalid_later_kind == "foreign":
        _, invalid_document_id = await app_factory.create_project_with_document()
    else:
        invalid_document_id = uuid4()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, assistant_id = await app_factory.seed_messages(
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
    checkpoint_history = _FakeCheckpointHistory()
    selections = [
        {
            **_selection(document_id),
            "debug_metrics": {"selected_line_count": 1},
        },
        {
            **_selection(invalid_document_id),
            "debug_metrics": {"selected_line_count": 2},
        },
    ]
    ordered_requests = selection_requests(*selections)
    admission_calls: list[tuple[ActiveSelectionRequest, ...]] = []
    admit_chat_selections = chat_run_service_module.admit_chat_selections

    async def record_admission(**kwargs: Any):
        admission_calls.append(tuple(kwargs["requests"]))
        return await admit_chat_selections(**kwargs)

    monkeypatch.setattr(
        chat_run_service_module,
        "admit_chat_selections",
        record_admission,
    )

    with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
        async with session_factory() as session:
            with pytest.raises(ChatSelectionContextInvalidError):
                await ChatRunService(
                    session,
                    checkpoint_history_dependency(
                        checkpoint_history=checkpoint_history
                    ),
                ).prepare_edit_for_streaming(
                    thread_id=thread_id,
                    human_message_id=human_id,
                    payload=chat_edit_command(
                        message="rejected replacement",
                        selection_intent=ExplicitEditSelections(ordered_requests),
                        workspace_state=chat_workspace_input(
                            open_document_ids=(document_id,),
                            active_document_id=document_id,
                            page_by_document_id={document_id: 7},
                        ),
                    ),
                )

    assert admission_calls == [ordered_requests]
    assert checkpoint_history.before_turn_calls == []
    assert not any(
        record.message == "selection_debug_metrics" for record in caplog.records
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace_state = await repository.read_thread_workspace_state(thread)
        messages = await repository.list_messages(thread_id)
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id
                    )
                )
            ).all()
        )

    assert workspace_state.open_document_ids == (document_id,)
    assert workspace_state.active_document_id == document_id
    assert workspace_state.page_by_document_id == {document_id: 1}
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]
    assert anchors == []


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
            payload=chat_edit_command(message="question saved before a crash"),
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
                payload=chat_edit_command(message="new question"),
            )

    assert checkpoint_history.before_turn_calls
    assert commit_events == []


async def test_prepare_edit_preserves_omitted_selection_in_human_update(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    selection = _selection(document_id)
    expected_selection = _expected_selection(selection)
    _, thread_id = await app_factory.create_thread(project_id=project_id)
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
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="new question"),
        )

    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    assert [selection.to_metadata() for selection in resolved.selections] == [
        expected_selection
    ]
    assert resolved.selection_was_explicit is False
    assert prepared.replacement_plan.human_message_update.content == "new question"


async def test_large_omitted_edit_serializes_once_at_settlement(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    selection = {
        **_selection(document_id),
        "text": "x" * MAX_SELECTION_TEXT_CHARS,
    }
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selections": [selection]}},
    )
    serialization_calls: list[Sequence[ChatSelectionSnapshot]] = []
    serialize = chat_repository_module.chat_selection_snapshots_to_metadata

    def record_serialization(
        selections: Sequence[ChatSelectionSnapshot],
    ) -> Any:
        serialization_calls.append(selections)
        return serialize(selections)

    monkeypatch.setattr(
        chat_repository_module,
        "chat_selection_snapshots_to_metadata",
        record_serialization,
    )
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="new question"),
        )

    assert serialization_calls == []
    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=prepared.replacement_plan,
        )

    assert serialization_calls == [resolved.selections]
    assert serialization_calls[0] is resolved.selections


async def test_prepare_edit_reuses_ordered_historical_selections_after_unlink(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    historical_selections = [
        {**_selection(document_id), "text": "first historical excerpt"},
        {**_selection(document_id), "text": "second historical excerpt"},
    ]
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
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(message="edited after unlink"),
        )

    assert [selection.text for selection in prepared.context.selections] == [
        "first historical excerpt",
        "second historical excerpt",
    ]
    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    assert resolved.selection_was_explicit is False
    assert [selection.to_metadata() for selection in resolved.selections] == (
        historical_selections
    )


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
        metadata_by_index={0: {"selections": [selection]}},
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
                selection_intent=ExplicitEditSelections(()),
            ),
        )

    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    assert resolved.selections == ()
    assert resolved.selection_was_explicit is True


async def test_prepare_edit_replaces_complete_collection_and_preserves_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_a_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    document_b_id = await app_factory.add_project_document(
        project_id,
        title="Document B",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, _assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={
            0: {
                "selections": [_selection(document_a_id)],
                "empty_response": False,
            }
        },
    )
    replacement_selections = [
        {**_selection(document_b_id), "text": "B replacement"},
        {**_selection(document_a_id), "text": "A replacement"},
    ]
    admitted_replacement_selections = [
        {**replacement_selections[0], "document_title": "Document B"},
        {**replacement_selections[1], "document_title": "Document A"},
    ]

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=chat_edit_command(
                message="new question",
                selection_intent=ExplicitEditSelections(
                    selection_requests(*replacement_selections)
                ),
            ),
        )

    assert [item.text for item in prepared.context.selections] == [
        "B replacement",
        "A replacement",
    ]
    assert [
        item.to_metadata() for item in prepared.context.selections
    ] == admitted_replacement_selections
    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    assert resolved.selection_was_explicit is True
    assert [selection.to_metadata() for selection in resolved.selections] == (
        admitted_replacement_selections
    )
    assert [
        draft.event for draft in prepared.replacement_plan.generated_context_drafts
    ] == ["active_selections"]
    assert prepared.replacement_plan.generated_context_drafts[0].metadata_json is None

    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=prepared.replacement_plan,
        )
        await session.commit()
    async with session_factory() as session:
        persisted_human = await session.get(ChatMessage, human_id)
    assert persisted_human is not None
    assert persisted_human.metadata_json == {
        "empty_response": False,
        "message_schema_version": 1,
        "selections": admitted_replacement_selections,
    }


async def test_prepare_edit_explicit_empty_clears_malformed_stored_selections(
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
            payload=chat_edit_command(
                message="new question",
                selection_intent=ExplicitEditSelections(()),
            ),
        )

    assert prepared.context.selections == ()
    assert prepared.replacement_plan is not None
    resolved = prepared.replacement_plan.human_message_update.resolved_selections
    assert resolved.selections == ()
    assert resolved.selection_was_explicit is True
    assert prepared.replacement_plan.generated_context_drafts == ()
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<active_selections" not in prepared.agent_input["messages"][0].content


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
        with pytest.raises(ChatSelectionsMetadataInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(message="new question"),
            )

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "old question"),
        (assistant_id, ChatMessageRole.ai, "old answer"),
    ]
    assert messages[0].metadata_json == malformed_metadata


@pytest.mark.parametrize("explicit_empty", [False, True], ids=["omitted", "explicit"])
async def test_prepare_edit_rejects_present_non_object_message_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    explicit_empty: bool,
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

    payload = (
        chat_edit_command(
            message="new question",
            selection_intent=ExplicitEditSelections(()),
        )
        if explicit_empty
        else chat_edit_command(message="new question")
    )
    async with session_factory() as session:
        with pytest.raises(ChatSelectionsMetadataInvalidError) as exc_info:
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=payload,
            )

    assert str(human_id) in str(exc_info.value)


async def test_prepare_edit_omitted_selections_rejects_empty_rects(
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
        metadata_by_index={0: {"selections": [legacy_selection]}},
    )

    async with session_factory() as session:
        with pytest.raises(ChatSelectionsMetadataInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_edit_for_streaming(
                thread_id=thread_id,
                human_message_id=human_id,
                payload=chat_edit_command(message="new question"),
            )
