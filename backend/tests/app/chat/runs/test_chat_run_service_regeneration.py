from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.turn_context as turn_context_module
from app.chat.context.types import PdfChatContextBaseline
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    InvalidChatRegenerationError,
)
from app.documents.models import Document, DocumentChatAnchor
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
)
from app.chat.runs.commands import ChatSubmitCommand
from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
from app.chat.runs.service import CanonicalRunBaseKind, ChatRunService, PreparedChatRun
from app.projects.models import ProjectDocument
from tests.app.chat_request_helpers import (
    chat_regenerate_command,
    chat_submit_command,
    checkpoint_history_dependency,
    selection_requests,
    workspace_command_fields,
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
    payload: ChatSubmitCommand,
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


async def test_prepare_answered_regeneration_targets_resolve_same_canonical_turn(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory(
        before_human_checkpoint_id="cp-before-target-human"
    )
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Explain the theorem"),
        answer=True,
    )
    assert admitted.assistant_id is not None

    async def fail_redundant_latest_human_query(*_args, **_kwargs):
        raise AssertionError("eligibility already resolved the latest human turn")

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_human_message",
        fail_redundant_latest_human_query,
    )

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        )
        prepared = await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.prepared.human_message_id,
            payload=chat_regenerate_command(),
        )
        assistant_target_prepared = (
            await service.prepare_regeneration_for_streaming_target(
                thread_id=thread_id,
                target_message_id=admitted.assistant_id,
                payload=chat_regenerate_command(),
            )
        )

    assert prepared.human_message_id == admitted.prepared.human_message_id
    assert prepared.turn_id == admitted.prepared.turn_id
    assert assistant_target_prepared.human_message_id == prepared.human_message_id
    assert assistant_target_prepared.turn_id == prepared.turn_id
    assert assistant_target_prepared.replacement_plan == prepared.replacement_plan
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    admitted = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Try once"),
        answer=False,
    )

    async def fail_redundant_latest_human_query(*_args, **_kwargs):
        raise AssertionError("eligibility already resolved the latest human turn")

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_human_message",
        fail_redundant_latest_human_query,
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.prepared.human_message_id,
            payload=chat_regenerate_command(),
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


async def test_regeneration_reuses_frozen_context_after_workspace_and_unlink_changes(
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
            payload=chat_submit_command(
                message="Explain this page",
                selections=selection_requests(*submitted_selections),
                agent_runtime_override=AgentRuntimeOverride(
                    route=AgentRouteOverride(
                        model="admitted-model",
                        provider="openai",
                        base_url="https://admitted.example.test/v1",
                    )
                ),
                **workspace_command_fields(
                    open_document_ids=(original_document_id, second_document_id),
                    active_document_id=original_document_id,
                    page_by_document_id={
                        original_document_id: 2,
                        second_document_id: 1,
                    },
                ),
            ),
            answer=True,
        )
    assert admitted.assistant_id is not None
    admitted_route = admitted.prepared.context.agent_runtime_override.route
    assert admitted_route is not None
    assert admitted_route.model == "admitted-model"

    async with session_factory() as session:
        repository = ChatRepository(session)
        persisted_drafts = (
            await repository.list_frozen_generated_context_for_human_turn(
                thread_id=thread_id,
                human_message_id=admitted.prepared.human_message_id,
                turn_id=admitted.prepared.turn_id,
            )
        )
        admitted_human = await repository.get_message(
            thread_id,
            admitted.prepared.human_message_id,
        )
        admitted_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == admitted.prepared.human_message_id
            )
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
    assert isinstance(admitted_turn_context, dict)
    assert admitted_turn_context["frozen_model_context"] == "\n\n".join(
        draft.content for draft in frozen_drafts
    )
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

    assert [(draft.event, draft.content) for draft in persisted_drafts] == [
        (draft.event, draft.content) for draft in frozen_drafts
    ]
    assert admitted_metadata == {
        "message_schema_version": 1,
        "selections": [frozen_selection, second_frozen_selection],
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
        original_project_link = await session.scalar(
            select(ProjectDocument).where(
                ProjectDocument.project_id == project_id,
                ProjectDocument.document_id == original_document_id,
            )
        )
        assert original_project_link is not None
        await session.delete(original_project_link)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[later_document_id],
            active_document_id=later_document_id,
            page_by_document_id={later_document_id: 7},
        )
        await session.commit()

    async def fail_legacy_sidecar_query(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("regeneration must not read legacy context sidecars")

    for method_name in (
        "list_project_document_context_for_human_turn",
        "list_frozen_generated_context_for_human_turn",
        "get_latest_reading_position_context_through_human",
        "get_latest_reading_position_context_before_human",
        "get_latest_reading_position_context",
    ):
        monkeypatch.setattr(
            ChatRepository,
            method_name,
            fail_legacy_sidecar_query,
        )

    async with session_factory() as session:
        regenerated = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        ).prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=admitted.assistant_id,
            payload=chat_regenerate_command(
                agent_runtime_override=AgentRuntimeOverride(
                    route=AgentRouteOverride(
                        model="current-model",
                        provider="openai",
                        base_url="https://current.example.test/v1",
                    )
                ),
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
    assert regenerated.context.baseline.to_metadata() == frozen_baseline_metadata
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
    assert regenerated.context.current_pdf.to_metadata() == {
        "name": "original.pdf",
        "document_id": original_document_id_string,
        "page": frozen_page_context,
    }
    regenerated_route = regenerated.context.agent_runtime_override.route
    assert regenerated_route is not None
    assert regenerated_route.model == "current-model"
    assert (
        regenerated.context.baseline.initial_current_pdf.to_metadata()["page"]
        == frozen_page_context
    )
    baseline_snapshots = regenerated.context.baseline.to_metadata()[
        "projectDocumentSnapshots"
    ]
    assert {snapshot["id"]: snapshot["title"] for snapshot in baseline_snapshots} == {
        original_document_id_string: "original.pdf",
        str(second_document_id): "second.pdf",
    }
    assert "projectDocuments" not in regenerated.context.baseline.to_metadata()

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


async def test_regeneration_rejects_missing_foreign_and_stale_targets(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    checkpoint_history = _FakeCheckpointHistory()
    first = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Second"),
        answer=True,
    )
    assert first.assistant_id is not None
    assert second.assistant_id is not None
    _, foreign_thread_id = await app_factory.create_thread()
    foreign = await _admit_turn(
        session_factory=session_factory,
        thread_id=foreign_thread_id,
        checkpoint_history=checkpoint_history,
        payload=chat_submit_command(message="Foreign"),
        answer=True,
    )
    assert foreign.assistant_id is not None

    async with session_factory() as session:
        service = ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=checkpoint_history),
        )
        canonical_messages = await service.repository.list_messages(thread_id)
        canonical_snapshot = [
            (
                message.id,
                message.role,
                message.content,
                deepcopy(message.metadata_json),
            )
            for message in canonical_messages
        ]
        checkpoint_calls_before_stale_target = list(
            checkpoint_history.before_turn_calls
        )
        for rejected_target in (
            uuid4(),
            foreign.assistant_id,
            first.assistant_id,
        ):
            with pytest.raises(
                InvalidChatRegenerationError,
                match="message target is stale",
            ):
                await service.prepare_regeneration_for_streaming_target(
                    thread_id=thread_id,
                    target_message_id=rejected_target,
                    payload=chat_regenerate_command(),
                )
        assert (
            checkpoint_history.before_turn_calls == checkpoint_calls_before_stale_target
        )
        assert [
            (
                message.id,
                message.role,
                message.content,
                deepcopy(message.metadata_json),
            )
            for message in await service.repository.list_messages(thread_id)
        ] == canonical_snapshot

        current = await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=second.assistant_id,
            payload=chat_regenerate_command(),
        )
        assert isinstance(
            current.replacement_plan,
            AnsweredRegenerationReplacementPlan,
        )
        assert (
            current.replacement_plan.expected_assistant_message_id
            == second.assistant_id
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
        payload=chat_submit_command(message="First"),
        answer=True,
    )
    second = await _admit_turn(
        session_factory=session_factory,
        thread_id=thread_id,
        checkpoint_history=setup_history,
        payload=chat_submit_command(message="Second"),
        answer=True,
    )
    assert second.assistant_id is not None
    missing_history = _FakeCheckpointHistory(before_human_checkpoint_id=None)

    async with session_factory() as session:
        with pytest.raises(ChatCheckpointUnavailableError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(checkpoint_history=missing_history),
            ).prepare_regeneration_for_streaming_target(
                thread_id=thread_id,
                target_message_id=second.assistant_id,
                payload=chat_regenerate_command(),
            )
