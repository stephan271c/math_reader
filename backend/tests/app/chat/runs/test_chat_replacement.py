from __future__ import annotations

import inspect
from collections.abc import Sequence
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.runs.service as chat_run_service_module
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import InvalidChatRegenerationError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    EditReplacementPlan,
    RegenerationReplacementPlan,
    UnansweredRegenerationReplacementPlan,
    apply_replacement_plan,
)
from app.chat.runs.commands import (
    EditSelectionIntent,
    ExplicitEditSelections,
    OmittedEditSelections,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentChatAnchorCreate, DocumentChatAnchorPageCreate
from tests.app.factories import AppTestFactory
from tests.app.chat_selection_helpers import admitted_chat_selection
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat.generated_context_helpers import generated_context_draft


def _selection(document_id: UUID, *, text: str) -> ChatSelectionSnapshot:
    return admitted_chat_selection(
        {
            "document_id": str(document_id),
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "sentence_indices": [0],
            "source_offsets": {"start": 2, "end": 8},
            "text": text,
        }
    )


def _selection_metadata(selection: ChatSelectionSnapshot) -> ChatMessageMetadata:
    return {"selections": [selection.to_metadata()]}


async def _create_anchored_human_message(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> tuple[UUID, UUID, UUID, UUID, UUID]:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Original anchor document")
    await app_factory.link_document(project_id, document_id)
    original_selection = _selection(document_id, text="original selection")
    [human_message_id] = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "original prompt")],
        metadata_by_index={0: _selection_metadata(original_selection)},
    )
    async with session_factory() as session:
        human_message = await session.get(ChatMessage, human_message_id)
        assert human_message is not None
        await DocumentChatAnchorService(
            DocumentsRepository(session),
            DocumentChatAnchorRepository(session),
        ).reconcile_for_submitted_message_selections(
            human_message=human_message,
            selections=[original_selection],
        )
        [created] = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        anchor_id = created.id
        await session.commit()
    return project_id, thread_id, human_message_id, document_id, anchor_id


def _edit_replacement_plan(
    *,
    human_message_id: UUID,
    metadata_json: ChatMessageMetadata | None,
    selection_intent: EditSelectionIntent[
        ChatSelectionSnapshot
    ] = OmittedEditSelections(),
) -> EditReplacementPlan:
    turn_id = uuid4()
    return EditReplacementPlan(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(),
        selection_intent=selection_intent,
        human_message_update=ChatMessageUpdatePlan(
            content="edited prompt",
            metadata_json=metadata_json,
        ),
    )


async def _turn_id(
    session: AsyncSession,
    human_message_id: UUID,
) -> UUID:
    human_message = await session.get(ChatMessage, human_message_id)
    assert human_message is not None
    assert human_message.turn_id is not None
    return human_message.turn_id


async def _assert_stale_regeneration_preserves_transcript(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: RegenerationReplacementPlan,
    expected_error: type[Exception],
    message_match: str,
) -> None:
    def snapshot(messages: Sequence[ChatMessage]) -> list[tuple[object, ...]]:
        return [
            (
                message.id,
                message.thread_id,
                message.role,
                message.content,
                deepcopy(message.metadata_json),
                message.turn_id,
                message.is_generated_context,
                message.context_event,
                message.context_human_message_id,
                message.created_at,
                message.updated_at,
            )
            for message in messages
        ]

    transcript_before = snapshot(await repository.list_messages(thread_id))

    with pytest.raises(expected_error, match=message_match):
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )

    assert snapshot(await repository.list_messages(thread_id)) == transcript_before


def test_prepared_replacement_plan_round_trips_complete_plural_edit_intent() -> None:
    document_a_id = uuid4()
    document_b_id = uuid4()
    selections = [
        _selection(document_a_id, text="first"),
        _selection(document_b_id, text="second"),
    ]
    human_message_id = uuid4()
    turn_id = uuid4()
    draft = generated_context_draft(
        event="active_selections",
        content="ordered plural context",
        metadata_json={
            "selections": [selection.to_metadata() for selection in selections]
        },
    )
    source_metadata: ChatMessageMetadata = {
        "selections": [selection.to_metadata() for selection in selections],
        "empty_response": False,
    }
    plan = EditReplacementPlan(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(uuid4(),),
        selection_intent=ExplicitEditSelections(selections),
        human_message_update=ChatMessageUpdatePlan(
            content="edited",
            metadata_json=source_metadata,
        ),
        generated_context_drafts=(draft,),
    )

    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input={"messages": [HumanMessage(content="edited")]},
        context=_prepared_pdf_chat_context(project_id=uuid4(), selections=selections),
        canonical_base=CanonicalRunBase.clean_root(),
        replacement_plan=plan,
    )

    source_metadata["selections"][0]["text"] = "mutated source metadata"
    restored = prepared.replacement_plan

    assert isinstance(restored, EditReplacementPlan)
    assert isinstance(restored.selection_intent, ExplicitEditSelections)
    assert restored.selection_intent.selections == tuple(selections)
    assert restored.human_message_update.metadata_json == {
        "selections": [selection.to_metadata() for selection in selections],
        "empty_response": False,
    }
    assert restored.generated_context_drafts == (draft,)
    assert restored.generated_context_drafts[0] is draft

    assert restored.human_message_update.metadata_json is not None
    restored.human_message_update.metadata_json["selections"][0]["text"] = (
        "mutated materialized metadata"
    )
    materialized_again = prepared.replacement_plan
    assert isinstance(materialized_again, EditReplacementPlan)
    assert materialized_again.human_message_update.metadata_json == {
        "selections": [selection.to_metadata() for selection in selections],
        "empty_response": False,
    }
    assert materialized_again.generated_context_drafts[0] is draft


async def test_regeneration_replacement_settles_current_answered_and_unanswered_turns(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, answered_thread_id = await app_factory.create_thread()
    answered_human_id, answered_assistant_id = await app_factory.seed_messages(
        answered_thread_id,
        [
            (ChatMessageRole.human, "answered question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    _, unanswered_thread_id = await app_factory.create_thread()
    [unanswered_human_id] = await app_factory.seed_messages(
        unanswered_thread_id,
        [(ChatMessageRole.human, "unanswered question")],
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=answered_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=answered_human_id,
                turn_id=await _turn_id(session, answered_human_id),
                expected_assistant_message_id=answered_assistant_id,
            ),
        )
        await apply_replacement_plan(
            repository=repository,
            thread_id=unanswered_thread_id,
            replacement_plan=UnansweredRegenerationReplacementPlan(
                human_message_id=unanswered_human_id,
                turn_id=await _turn_id(session, unanswered_human_id),
            ),
        )

        assert [
            message.id for message in await repository.list_messages(answered_thread_id)
        ] == [answered_human_id]
        assert [
            message.id
            for message in await repository.list_messages(unanswered_thread_id)
        ] == [unanswered_human_id]


async def test_regeneration_settlement_does_not_recheck_preceding_ancestry(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    predecessor_id, human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "noncanonical predecessor"),
            (ChatMessageRole.human, "prepared target"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=await _turn_id(session, human_id),
                expected_assistant_message_id=assistant_id,
            ),
        )

        assert [
            message.id for message in await repository.list_messages(thread_id)
        ] == [
            predecessor_id,
            human_id,
        ]


async def test_regeneration_settlement_rejects_newer_human_and_different_assistant(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, newer_human_thread_id = await app_factory.create_thread()
    newer_human_id, newer_human_assistant_id = await app_factory.seed_messages(
        newer_human_thread_id,
        [
            (ChatMessageRole.human, "prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )
    _, different_assistant_thread_id = await app_factory.create_thread()
    (
        different_assistant_human_id,
        expected_assistant_id,
    ) = await app_factory.seed_messages(
        different_assistant_thread_id,
        [
            (ChatMessageRole.human, "prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        newer_human_turn_id = await _turn_id(session, newer_human_id)
        await repository.create_message(
            thread_id=newer_human_thread_id,
            role=ChatMessageRole.human,
            content="newer question",
            turn_id=uuid4(),
        )
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=newer_human_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=newer_human_id,
                turn_id=newer_human_turn_id,
                expected_assistant_message_id=newer_human_assistant_id,
            ),
            expected_error=InvalidChatRegenerationError,
            message_match="user target is stale",
        )

        different_assistant_turn_id = await _turn_id(
            session, different_assistant_human_id
        )
        await repository.create_message(
            thread_id=different_assistant_thread_id,
            role=ChatMessageRole.ai,
            content="different answer",
            turn_id=different_assistant_turn_id,
        )
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=different_assistant_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=different_assistant_human_id,
                turn_id=different_assistant_turn_id,
                expected_assistant_message_id=expected_assistant_id,
            ),
            expected_error=InvalidChatRegenerationError,
            message_match="answer state or assistant target is stale",
        )


async def test_regeneration_settlement_rejects_changed_answer_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, answered_thread_id = await app_factory.create_thread()
    answered_human_id, answered_assistant_id = await app_factory.seed_messages(
        answered_thread_id,
        [
            (ChatMessageRole.human, "answered prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )
    _, unanswered_thread_id = await app_factory.create_thread()
    [unanswered_human_id] = await app_factory.seed_messages(
        unanswered_thread_id,
        [(ChatMessageRole.human, "unanswered prepared target")],
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        answered_turn_id = await _turn_id(session, answered_human_id)
        answered_assistant = await session.get(ChatMessage, answered_assistant_id)
        assert answered_assistant is not None
        await session.delete(answered_assistant)
        await session.flush()
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=answered_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=answered_human_id,
                turn_id=answered_turn_id,
                expected_assistant_message_id=answered_assistant_id,
            ),
            expected_error=InvalidChatRegenerationError,
            message_match="answer state or assistant target is stale",
        )

        unanswered_turn_id = await _turn_id(session, unanswered_human_id)
        await repository.create_message(
            thread_id=unanswered_thread_id,
            role=ChatMessageRole.ai,
            content="new answer",
            turn_id=unanswered_turn_id,
        )
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=unanswered_thread_id,
            replacement_plan=UnansweredRegenerationReplacementPlan(
                human_message_id=unanswered_human_id,
                turn_id=unanswered_turn_id,
            ),
            expected_error=InvalidChatRegenerationError,
            message_match="answer state or assistant target is stale",
        )


async def test_regeneration_settlement_rejects_changed_or_missing_turn_identity(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, changed_human_thread_id = await app_factory.create_thread()
    changed_human_id, changed_human_assistant_id = await app_factory.seed_messages(
        changed_human_thread_id,
        [
            (ChatMessageRole.human, "changed-turn prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )
    _, missing_human_thread_id = await app_factory.create_thread()
    missing_human_id, missing_human_assistant_id = await app_factory.seed_messages(
        missing_human_thread_id,
        [
            (ChatMessageRole.human, "missing-turn prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )
    _, changed_assistant_thread_id = await app_factory.create_thread()
    changed_assistant_human_id, changed_assistant_id = await app_factory.seed_messages(
        changed_assistant_thread_id,
        [
            (ChatMessageRole.human, "assistant-turn prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        changed_human_turn_id = await _turn_id(session, changed_human_id)
        changed_human = await session.get(ChatMessage, changed_human_id)
        assert changed_human is not None
        changed_human.turn_id = uuid4()
        await session.flush()
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=changed_human_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=changed_human_id,
                turn_id=changed_human_turn_id,
                expected_assistant_message_id=changed_human_assistant_id,
            ),
            expected_error=RuntimeError,
            message_match="settlement turn is stale",
        )

        missing_human_turn_id = await _turn_id(session, missing_human_id)
        missing_human = await session.get(ChatMessage, missing_human_id)
        assert missing_human is not None
        missing_human.turn_id = None
        await session.flush()
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=missing_human_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=missing_human_id,
                turn_id=missing_human_turn_id,
                expected_assistant_message_id=missing_human_assistant_id,
            ),
            expected_error=RuntimeError,
            message_match="settlement turn is stale",
        )

        changed_assistant_turn_id = await _turn_id(session, changed_assistant_human_id)
        changed_assistant = await session.get(ChatMessage, changed_assistant_id)
        assert changed_assistant is not None
        changed_assistant.turn_id = uuid4()
        await session.flush()
        await _assert_stale_regeneration_preserves_transcript(
            repository=repository,
            thread_id=changed_assistant_thread_id,
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=changed_assistant_human_id,
                turn_id=changed_assistant_turn_id,
                expected_assistant_message_id=changed_assistant_id,
            ),
            expected_error=RuntimeError,
            message_match="settlement turn is stale",
        )


def test_prepared_run_keeps_replacement_plan_typed_without_snapshot_hydration() -> None:
    source = inspect.getsource(chat_run_service_module.PreparedChatRun)

    assert "hydrate_generated_context_snapshot" not in source
    for removed_name in (
        "_serialized_context_drafts",
        "_serialize_replacement_plan",
        "_deserialize_context_drafts",
        "_deserialize_replacement_plan",
    ):
        assert not hasattr(chat_run_service_module, removed_name)


@pytest.mark.parametrize("explicit_empty", [False, True], ids=["non-empty", "empty"])
async def test_edit_replacement_reconciles_from_exact_admitted_tuple(
    explicit_empty: bool,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document()
    [human_message_id] = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "original prompt")],
    )
    metadata_selection = _selection(document_id, text="metadata projection")
    admitted_selections = (
        ()
        if explicit_empty
        else (
            _selection(document_id, text="admitted first"),
            _selection(document_id, text="admitted second"),
        )
    )
    selection_intent = ExplicitEditSelections(admitted_selections)
    reconciled_selections: list[Sequence[ChatSelectionSnapshot]] = []

    async def record_reconciliation(
        self: DocumentChatAnchorService,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelectionSnapshot],
    ) -> None:
        del self, human_message
        reconciled_selections.append(selections)

    monkeypatch.setattr(
        DocumentChatAnchorService,
        "reconcile_for_submitted_message_selections",
        record_reconciliation,
    )

    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json=_selection_metadata(metadata_selection),
                selection_intent=selection_intent,
            ),
        )
        message = await session.get(ChatMessage, human_message_id)

    assert reconciled_selections == [selection_intent.selections]
    assert reconciled_selections[0] is selection_intent.selections
    assert message is not None
    assert message.metadata_json == _selection_metadata(metadata_selection)


async def test_edit_replacement_omitted_selections_leave_anchors_untouched(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        _,
        thread_id,
        human_message_id,
        document_id,
        original_anchor_id,
    ) = await _create_anchored_human_message(
        session_factory=session_factory,
        app_factory=app_factory,
    )
    original_selection = _selection(document_id, text="original selection")

    async def reject_reconciliation(
        self: DocumentChatAnchorService,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelectionSnapshot],
    ) -> None:
        del self, human_message, selections
        raise AssertionError("Omitted edit selections must not reconcile anchors.")

    monkeypatch.setattr(
        DocumentChatAnchorService,
        "reconcile_for_submitted_message_selections",
        reject_reconciliation,
    )

    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json=_selection_metadata(original_selection),
            ),
        )
        anchor = await session.get(DocumentChatAnchor, original_anchor_id)
        message = await session.get(ChatMessage, human_message_id)

        assert anchor is not None
        assert anchor.source == DocumentChatAnchorSource.submitted_selection
        assert anchor.selection_index == 0
        assert anchor.selected_text == "original selection"
        assert message is not None
        assert message.metadata_json == _selection_metadata(original_selection)


async def test_edit_replacement_explicit_empty_removes_only_submitted_anchors(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    (
        _,
        thread_id,
        human_message_id,
        document_id,
        submitted_anchor_id,
    ) = await _create_anchored_human_message(
        session_factory=session_factory,
        app_factory=app_factory,
    )
    async with session_factory() as session:
        manual = await DocumentChatAnchorService(
            DocumentsRepository(session),
            DocumentChatAnchorRepository(session),
        ).create_anchor(
            document_id=document_id,
            payload=DocumentChatAnchorCreate(
                thread_id=thread_id,
                message_id=human_message_id,
                selected_text="manual selection",
                pages=[
                    DocumentChatAnchorPageCreate(
                        page_index=0,
                        rects=[{"x0": 5, "y0": 6, "x1": 7, "y1": 8}],
                    )
                ],
            ),
        )
        manual_anchor_id = UUID(str(manual.id))
        await session.commit()

    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json=None,
                selection_intent=ExplicitEditSelections(()),
            ),
        )
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id,
                        DocumentChatAnchor.message_id == human_message_id,
                    )
                )
            ).all()
        )
        message = await session.get(ChatMessage, human_message_id)

        assert await session.get(DocumentChatAnchor, submitted_anchor_id) is None
        assert [UUID(str(anchor.id)) for anchor in anchors] == [manual_anchor_id]
        assert anchors[0].source is DocumentChatAnchorSource.manual
        assert anchors[0].selection_index is None
        assert message is not None
        assert message.metadata_json is None


async def test_edit_replacement_grows_reorders_shrinks_and_changes_documents_by_index(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    (
        project_id,
        thread_id,
        human_message_id,
        document_a_id,
        original_anchor_id,
    ) = await _create_anchored_human_message(
        session_factory=session_factory,
        app_factory=app_factory,
    )
    document_b_id = await app_factory.create_document(title="Document B")
    await app_factory.link_document(project_id, document_b_id)
    duplicate = _selection(document_a_id, text="exact duplicate")
    grown = [
        _selection(document_a_id, text="updated A"),
        _selection(document_b_id, text="B at one"),
        duplicate,
        duplicate,
    ]

    async with session_factory() as session:
        repository = ChatRepository(session)
        original_anchor = await session.get(DocumentChatAnchor, original_anchor_id)
        assert original_anchor is not None
        original_created_at = original_anchor.created_at
        original_updated_at = original_anchor.updated_at
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json={
                    "selections": [selection.to_metadata() for selection in grown]
                },
                selection_intent=ExplicitEditSelections(grown),
            ),
        )
        grown_anchors = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        grown_ids = [UUID(str(anchor.id)) for anchor in grown_anchors]

        assert [anchor.selection_index for anchor in grown_anchors] == [0, 1, 2, 3]
        assert [anchor.document_id for anchor in grown_anchors] == [
            document_a_id,
            document_b_id,
            document_a_id,
            document_a_id,
        ]
        assert [anchor.selected_text for anchor in grown_anchors] == [
            "updated A",
            "B at one",
            "exact duplicate",
            "exact duplicate",
        ]
        assert grown_ids[0] == original_anchor_id
        assert len(set(grown_ids)) == 4
        assert grown_anchors[0].created_at == original_created_at
        assert grown_anchors[0].updated_at >= original_updated_at
        assert all(anchor.created_at is not None for anchor in grown_anchors)
        assert all(anchor.updated_at is not None for anchor in grown_anchors)
        grown_created_at = [anchor.created_at for anchor in grown_anchors]
        grown_updated_at = [anchor.updated_at for anchor in grown_anchors]

        reordered_and_shrunk = [
            _selection(document_b_id, text="B moved to zero"),
            _selection(document_a_id, text="A moved to one"),
        ]
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json={
                    "selections": [
                        selection.to_metadata() for selection in reordered_and_shrunk
                    ]
                },
                selection_intent=ExplicitEditSelections(reordered_and_shrunk),
            ),
        )
        final_anchors = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )

        assert [anchor.selection_index for anchor in final_anchors] == [0, 1]
        assert [anchor.document_id for anchor in final_anchors] == [
            document_b_id,
            document_a_id,
        ]
        assert [anchor.selected_text for anchor in final_anchors] == [
            "B moved to zero",
            "A moved to one",
        ]
        assert [UUID(str(anchor.id)) for anchor in final_anchors] == grown_ids[:2]
        assert [anchor.created_at for anchor in final_anchors] == grown_created_at[:2]
        assert all(
            anchor.updated_at >= previous_updated_at
            for anchor, previous_updated_at in zip(
                final_anchors,
                grown_updated_at,
                strict=False,
            )
        )
        assert await session.get(DocumentChatAnchor, grown_ids[2]) is None
        assert await session.get(DocumentChatAnchor, grown_ids[3]) is None


async def test_edit_replacement_rolls_back_message_and_anchor_collection_together(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    (
        project_id,
        thread_id,
        human_message_id,
        document_id,
        original_anchor_id,
    ) = await _create_anchored_human_message(
        session_factory=session_factory,
        app_factory=app_factory,
    )
    document_b_id = await app_factory.create_document(title="Rollback document B")
    await app_factory.link_document(project_id, document_b_id)
    replacement_selections = [
        _selection(document_b_id, text="replacement zero"),
        _selection(document_id, text="replacement one"),
    ]

    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=_edit_replacement_plan(
                human_message_id=human_message_id,
                metadata_json={
                    "selections": [
                        selection.to_metadata() for selection in replacement_selections
                    ]
                },
                selection_intent=ExplicitEditSelections(replacement_selections),
            ),
        )
        staged = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        assert [anchor.document_id for anchor in staged] == [
            document_b_id,
            document_id,
        ]
        await session.rollback()

    async with session_factory() as session:
        message = await session.get(ChatMessage, human_message_id)
        anchor = await session.get(DocumentChatAnchor, original_anchor_id)

        assert message is not None
        assert message.content == "original prompt"
        assert message.metadata_json == _selection_metadata(
            _selection(document_id, text="original selection")
        )
        assert anchor is not None
        assert anchor.source == DocumentChatAnchorSource.submitted_selection
        assert anchor.selection_index == 0
        assert anchor.document_id == document_id
        assert anchor.selected_text == "original selection"
        all_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == human_message_id,
                        DocumentChatAnchor.source
                        == DocumentChatAnchorSource.submitted_selection,
                    )
                )
            ).all()
        )
        assert [UUID(str(item.id)) for item in all_anchors] == [original_anchor_id]
