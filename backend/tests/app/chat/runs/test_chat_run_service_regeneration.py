from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import logging
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
import app.chat.runs.turn_context as turn_context_module
from app.chat.context.types import PdfChatContextBaseline
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatSelectionContextInvalidError,
    InvalidChatRegenerationError,
)
from app.documents.models import Document, DocumentChatAnchor
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.service import CanonicalRunBaseKind, ChatRunService, PreparedChatRun
from app.chat.schemas import ChatRegenerateRequest, ChatRunRequest
from tests.app.chat_request_helpers import (
    chat_run_request,
    checkpoint_history_dependency,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory
from tests.app.factories import AppTestFactory
from tests.app.chat.generated_context_helpers import generated_context_draft


@dataclass(frozen=True)
class _AdmittedTurn:
    thread_id: UUID
    prepared: PreparedChatRun
    assistant_id: UUID | None


async def _admit_turn(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
    checkpoint_history: _FakeCheckpointHistory,
    payload: ChatRunRequest,
    answer: bool,
) -> _AdmittedTurn:
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_new_run_for_streaming(thread_id=thread_id, payload=payload)
        await session.commit()

    assistant_id = None
    if answer:
        async with session_factory() as session:
            assistant = await ChatRepository(session).create_message(
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content=f"Answer to {payload.message}",
                turn_id=prepared.turn_id,
            )
            assistant_id = UUID(str(assistant.id))
            await session.commit()
    return _AdmittedTurn(
        thread_id=thread_id,
        prepared=prepared,
        assistant_id=assistant_id,
    )


async def test_prepare_answered_regeneration_targets_human_and_checkpoint_before_it(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-before-target-human"
    )
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_run_request(message="Explain the theorem"),
        answer=True,
    )
    assert admitted.assistant_id is not None

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(
                expected_assistant_message_id=admitted.assistant_id
            ),
        )

    assert prepared.human_message_id == admitted.prepared.human_message_id
    assert prepared.turn_id == admitted.prepared.turn_id
    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CHECKPOINT
    assert prepared.canonical_base.checkpoint_ref is not None
    assert (
        prepared.canonical_base.checkpoint_ref.checkpoint_id == "cp-before-target-human"
    )
    assert isinstance(
        prepared.replacement_plan,
        AnsweredRegenerationReplacementPlan,
    )
    assert (
        prepared.replacement_plan.expected_assistant_message_id == admitted.assistant_id
    )
    replay = prepared.agent_input["messages"][-1]
    assert isinstance(replay, HumanMessage)
    assert replay.id == str(admitted.prepared.human_message_id)
    assert replay.content == "Explain the theorem"


async def test_prepare_unanswered_regeneration_reuses_human_without_duplication(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_run_request(message="Try once"),
        answer=False,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(),
        )

    assert prepared.canonical_base.kind == CanonicalRunBaseKind.CLEAN_ROOT
    assert isinstance(
        prepared.replacement_plan,
        UnansweredRegenerationReplacementPlan,
    )
    assert checkpoint_history.before_turn_calls == []
    async with session_factory() as session:
        visible = [
            message
            for message in await ChatRepository(session).list_messages(thread_id)
            if message.role in (ChatMessageRole.human, ChatMessageRole.ai)
        ]
    assert [(message.id, message.content) for message in visible] == [
        (admitted.prepared.human_message_id, "Try once")
    ]


async def test_regeneration_reuses_frozen_context_after_workspace_changes(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, original_document_id = await app_factory.create_project_with_document(
        title="original.pdf"
    )
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="second.pdf",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    checkpoint_history = _FakeCheckpointHistory()
    original_document_id_string = str(original_document_id)
    frozen_selection = {
        "document_id": original_document_id_string,
        "document_title": "original.pdf",
        "pages": [
            {
                "page_index": 1,
                "rects": [{"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0}],
            }
        ],
        "text": "Frozen selected theorem text",
    }
    second_frozen_selection = {
        "document_id": str(second_document_id),
        "document_title": "second.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
        "text": "Second frozen excerpt",
    }
    submitted_selections = [
        {key: value for key, value in selection.items() if key != "document_title"}
        for selection in (frozen_selection, second_frozen_selection)
    ]
    frozen_statement = {
        "statement_index": 4,
        "name": "Frozen Theorem 4",
        "reference_names": ["Lemma 3"],
        "used_by_names": ["Corollary 5"],
        "markdown_start_line": 11,
        "markdown_end_line": 13,
        "proof_markdown_start_line": 15,
        "proof_markdown_end_line": 18,
    }
    frozen_drafts = (
        generated_context_draft(
            event="mentioned_statements",
            content=(
                f'<mentioned_statements document_id="{original_document_id_string}" '
                'document_title="original.pdf">\n'
                "Statements explicitly mentioned by the user:\n"
                "- Frozen Theorem 4\n"
                "  markdown_lines: 11-13\n"
                "  proof_markdown_lines: 15-18\n"
                "  references: Lemma 3\n"
                "  used_by: Corollary 5\n"
                "</mentioned_statements>"
            ),
            metadata_json={
                "document_id": original_document_id_string,
                "document_title": "original.pdf",
                "mentioned_statements": [frozen_statement],
            },
        ),
        generated_context_draft(
            event="active_selections",
            content=(
                '<active_selections count="2">\n'
                '  <selection index="0">\n'
                f"    Document id: {original_document_id_string}\n"
                "    Document title: original.pdf\n"
                "    Pages: 2\n"
                "    Text:\n"
                "      Frozen selected theorem text\n"
                "  </selection>\n"
                '  <selection index="1">\n'
                f"    Document id: {second_document_id}\n"
                "    Document title: second.pdf\n"
                "    Pages: 1\n"
                "    Text:\n"
                "      Second frozen excerpt\n"
                "  </selection>\n"
                "</active_selections>"
            ),
            metadata_json={"selections": [frozen_selection, second_frozen_selection]},
        ),
    )

    async with session_factory() as session:
        await ChatRepository(session).update_thread_workspace_state(
            thread_id,
            open_document_ids=[original_document_id, second_document_id],
            active_document_id=original_document_id,
            page_by_document_id={original_document_id: 2, second_document_id: 1},
        )
        await session.commit()

    with monkeypatch.context() as admission_patch:
        admission_patch.setattr(
            turn_context_module,
            "build_generated_context_drafts",
            lambda _inputs: frozen_drafts,
        )
        admitted = await _admit_turn(
            session_factory=session_factory,
            thread_id=thread_id,
            checkpoint_history=checkpoint_history,
            payload=chat_run_request(
                message="Explain this page",
                selections=submitted_selections,
                agentModel="admitted-model",
                agentProvider="openai",
                agentBaseUrl="https://admitted.example.test/v1",
                workspaceState={
                    "openDocumentIds": [
                        original_document_id_string,
                        str(second_document_id),
                    ],
                    "activeDocumentId": original_document_id_string,
                    "pageByDocumentId": {
                        original_document_id_string: 2,
                        str(second_document_id): 1,
                    },
                },
            ),
            answer=True,
        )
    assert admitted.assistant_id is not None
    admitted_route = admitted.prepared.context["agentRuntimeOverride"].route
    assert admitted_route is not None
    assert admitted_route.model == "admitted-model"

    async with session_factory() as session:
        repository = ChatRepository(session)
        persisted_drafts = (
            await repository.list_generated_context_drafts_for_human_turn(
                thread_id=thread_id,
                human_message_id=admitted.prepared.human_message_id,
                turn_id=admitted.prepared.turn_id,
            )
        )
        admitted_human = await repository.get_message(
            thread_id,
            admitted.prepared.human_message_id,
        )
        admitted_thread = await repository.get_thread_basic(thread_id)
        assert admitted_thread is not None
        assert isinstance(admitted_thread.metadata_json, dict)
        frozen_baseline_metadata = deepcopy(
            admitted_thread.metadata_json["context_baseline"]
        )
        frozen_baseline = PdfChatContextBaseline.from_metadata(frozen_baseline_metadata)
        admitted_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(
                        DocumentChatAnchor.message_id
                        == admitted.prepared.human_message_id
                    )
                    .order_by(DocumentChatAnchor.selection_index)
                )
            ).all()
        )

    assert admitted_human is not None
    admitted_metadata = deepcopy(admitted_human.metadata_json)
    admitted_anchor_facts = [
        (
            UUID(str(anchor.id)),
            UUID(str(anchor.document_id)),
            anchor.selection_index,
            anchor.selected_text,
            deepcopy(anchor.pages_json),
        )
        for anchor in admitted_anchors
    ]

    assert persisted_drafts == frozen_drafts
    assert admitted_metadata == {
        "selections": [frozen_selection, second_frozen_selection]
    }
    assert [
        (document_id, selection_index, selected_text)
        for _, document_id, selection_index, selected_text, _ in admitted_anchor_facts
    ] == [
        (original_document_id, 0, "Frozen selected theorem text"),
        (second_document_id, 1, "Second frozen excerpt"),
    ]

    later_document_id = await app_factory.add_project_document(
        project_id,
        title="later.pdf",
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        original_document = await session.get(Document, original_document_id)
        second_document = await session.get(Document, second_document_id)
        assert original_document is not None
        assert second_document is not None
        original_document.title = "renamed-original.pdf"
        second_document.title = "renamed-second.pdf"
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[later_document_id],
            active_document_id=later_document_id,
            page_by_document_id={later_document_id: 7},
        )
        await session.commit()

    async with session_factory() as session:
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=admitted.prepared.human_message_id,
            payload=ChatRegenerateRequest(
                expected_assistant_message_id=admitted.assistant_id,
                agentModel="current-model",
                agentProvider="openai",
                agentBaseUrl="https://current.example.test/v1",
            ),
        )
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        workspace_after_regeneration = await ChatRepository(
            session
        ).read_thread_workspace_state(thread)
        regenerated_human = await ChatRepository(session).get_message(
            thread_id,
            admitted.prepared.human_message_id,
        )
        regenerated_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(
                        DocumentChatAnchor.message_id
                        == admitted.prepared.human_message_id
                    )
                    .order_by(DocumentChatAnchor.selection_index)
                )
            ).all()
        )

    assert workspace_after_regeneration.open_document_ids == (later_document_id,)
    assert workspace_after_regeneration.active_document_id == later_document_id
    assert workspace_after_regeneration.page_by_document_id == {later_document_id: 7}
    assert regenerated_human is not None
    assert regenerated_human.metadata_json == admitted_metadata
    assert isinstance(thread.metadata_json, dict)
    assert thread.metadata_json["context_baseline"] == frozen_baseline_metadata
    assert (
        PdfChatContextBaseline.from_metadata(thread.metadata_json["context_baseline"])
        == frozen_baseline
    )
    assert regenerated.context["contextBaseline"] == frozen_baseline_metadata
    assert [
        (
            UUID(str(anchor.id)),
            UUID(str(anchor.document_id)),
            anchor.selection_index,
            anchor.selected_text,
            deepcopy(anchor.pages_json),
        )
        for anchor in regenerated_anchors
    ] == admitted_anchor_facts

    frozen_page_context = {
        "page_index": 1,
        "markdown_window": None,
    }
    assert regenerated.context["currentPdf"] == {
        "name": "original.pdf",
        "document_id": original_document_id_string,
        "page": frozen_page_context,
    }
    assert [
        selection.to_metadata() for selection in regenerated.context["selections"]
    ] == [
        frozen_selection,
        second_frozen_selection,
    ]
    regenerated_route = regenerated.context["agentRuntimeOverride"].route
    assert regenerated_route is not None
    assert regenerated_route.model == "current-model"
    assert (
        regenerated.context["contextBaseline"]["initialCurrentPdf"]["page"]
        == frozen_page_context
    )
    baseline_snapshots = regenerated.context["contextBaseline"][
        "projectDocumentSnapshots"
    ]
    assert {snapshot["id"]: snapshot["title"] for snapshot in baseline_snapshots} == {
        original_document_id_string: "original.pdf",
        str(second_document_id): "second.pdf",
    }
    assert "projectDocuments" not in regenerated.context["contextBaseline"]

    messages = regenerated.agent_input["messages"]
    assert len(messages) == 2
    system_message, human_message = messages
    assert isinstance(system_message, SystemMessage)
    assert isinstance(system_message.content, str)
    assert 'title="original.pdf"' in system_message.content
    assert 'title="second.pdf"' in system_message.content
    assert system_message.content.index('title="original.pdf"') < (
        system_message.content.index('title="second.pdf"')
    )
    original_document_line = next(
        line
        for line in system_message.content.splitlines()
        if f'document_id="{original_document_id_string}"' in line
    )
    assert 'current="true"' in original_document_line
    assert system_message.content.endswith(
        "\n\n".join(draft.content for draft in frozen_drafts)
    )
    assert "later.pdf" not in system_message.content
    assert str(later_document_id) not in system_message.content
    assert isinstance(human_message, HumanMessage)
    assert human_message.id == str(admitted.prepared.human_message_id)
    assert human_message.content == "Explain this page"


@pytest.mark.parametrize("invalid_later_kind", ["foreign", "unknown"])
async def test_regeneration_rejects_invalid_later_selection_without_side_effects(
    invalid_later_kind: str,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    if invalid_later_kind == "foreign":
        _, invalid_document_id = await app_factory.create_project_with_document()
    else:
        invalid_document_id = uuid4()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selections = [
        {
            "document_id": str(document_id),
            "text": "valid first",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
        },
        {
            "document_id": str(invalid_document_id),
            "text": "invalid second",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
        },
    ]
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selections": selections}},
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 3},
        )
        await session.commit()
    checkpoint_history = _FakeCheckpointHistory()

    with caplog.at_level(logging.INFO, logger=chat_run_service_module.__name__):
        async with session_factory() as session:
            with pytest.raises(ChatSelectionContextInvalidError):
                await ChatRunService(
                    session,
                    checkpoint_history_dependency(
                        checkpoint_history=checkpoint_history
                    ),
                ).prepare_regeneration(
                    thread_id=thread_id,
                    human_message_id=human_id,
                    payload=ChatRegenerateRequest(
                        expected_assistant_message_id=assistant_id
                    ),
                )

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
    assert workspace_state.page_by_document_id == {document_id: 3}
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question"),
        (assistant_id, ChatMessageRole.ai, "answer"),
    ]
    assert messages[0].metadata_json == {"selections": selections}
    assert anchors == []


async def test_regeneration_rejects_stale_nonlatest_and_state_mismatched_targets(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    first = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_run_request(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_run_request(message="Second"),
        answer=True,
    )
    assert first.assistant_id is not None
    assert second.assistant_id is not None

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        )
        with pytest.raises(InvalidChatRegenerationError, match="user target is stale"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=first.prepared.human_message_id,
                payload=ChatRegenerateRequest(
                    expected_assistant_message_id=first.assistant_id
                ),
            )
        with pytest.raises(InvalidChatRegenerationError, match="answer state"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(),
            )
        with pytest.raises(InvalidChatRegenerationError, match="assistant target"):
            await service.prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(expected_assistant_message_id=uuid4()),
            )


async def test_noninitial_regeneration_rejects_missing_canonical_predecessor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    setup_history = _FakeCheckpointHistory()
    await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=chat_run_request(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=chat_run_request(message="Second"),
        answer=True,
    )
    assert second.assistant_id is not None
    missing_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=missing_history),
            ).prepare_regeneration(
                thread_id=thread_id,
                human_message_id=second.prepared.human_message_id,
                payload=ChatRegenerateRequest(
                    expected_assistant_message_id=second.assistant_id
                ),
            )


async def test_regeneration_target_projects_answered_and_unanswered_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, answered_thread_id = await app_factory.create_thread()
    history = _FakeCheckpointHistory()
    answered = await _admit_turn(
        session_factory=session_factory,
        thread_id=answered_thread_id,
        checkpoint_history=history,
        payload=chat_run_request(message="Answered"),
        answer=True,
    )
    assert answered.assistant_id is not None
    _, unanswered_thread_id = await app_factory.create_thread()
    unanswered = await _admit_turn(
        session_factory=session_factory,
        thread_id=unanswered_thread_id,
        checkpoint_history=history,
        payload=chat_run_request(message="Unanswered"),
        answer=False,
    )

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=history),
        )
        answered_target = await service.regeneration_target(
            thread_id=answered_thread_id
        )
        unanswered_target = await service.regeneration_target(
            thread_id=unanswered_thread_id
        )

    assert answered_target.human_message_id == answered.prepared.human_message_id
    assert answered_target.expected_assistant_message_id == answered.assistant_id
    assert unanswered_target.human_message_id == unanswered.prepared.human_message_id
    assert unanswered_target.expected_assistant_message_id is None
