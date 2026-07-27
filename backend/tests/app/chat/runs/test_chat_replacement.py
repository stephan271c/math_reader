from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    hydrate_chat_selection_snapshots,
)
from app.chat.context.turn_context_snapshot import snapshot_from_generated_context
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    EditReplacementPlan,
    UnansweredRegenerationReplacementPlan,
    apply_replacement_plan,
)
from app.chat.runs.commands import (
    EditSelectionIntent,
    ExplicitEditSelections,
    OmittedEditSelections,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.runs.message_metadata import ResolvedEditSelections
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
    return {
        "message_schema_version": 1,
        "selections": [selection.to_metadata()],
    }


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
    if isinstance(selection_intent, ExplicitEditSelections):
        resolved_selections = ResolvedEditSelections(
            selections=selection_intent.selections,
            selection_was_explicit=True,
        )
    else:
        resolved_selections = ResolvedEditSelections(
            selections=(
                tuple(
                    hydrate_chat_selection_snapshots(
                        metadata_json["selections"],
                        require_non_empty=True,
                    )
                )
                if metadata_json is not None and "selections" in metadata_json
                else ()
            ),
            selection_was_explicit=False,
        )
    return EditReplacementPlan(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(),
        human_message_update=ChatMessageUpdatePlan(
            content="edited prompt",
            resolved_selections=resolved_selections,
            turn_context=snapshot_from_generated_context(
                selections=resolved_selections.selections,
                generated_context_drafts=(),
                prior_last_announced_reading_position=None,
            ),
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


def test_prepared_replacement_plan_retains_one_immutable_selection_owner() -> None:
    document_a_id = uuid4()
    document_b_id = uuid4()
    selections = [
        _selection(document_a_id, text="first"),
        _selection(document_b_id, text="second"),
    ]
    expected_selections = tuple(selections)
    human_message_id = uuid4()
    turn_id = uuid4()
    draft = generated_context_draft(
        event="active_selections",
        content="ordered plural context",
        metadata_json={
            "selections": [selection.to_metadata() for selection in selections]
        },
    )
    resolved_selections = ResolvedEditSelections(
        selections=expected_selections,
        selection_was_explicit=True,
    )
    plan = EditReplacementPlan(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(uuid4(),),
        human_message_update=ChatMessageUpdatePlan(
            content="edited",
            resolved_selections=resolved_selections,
            turn_context=snapshot_from_generated_context(
                selections=expected_selections,
                generated_context_drafts=(draft,),
                prior_last_announced_reading_position=None,
            ),
        ),
        generated_context_drafts=(draft,),
    )

    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input={"messages": [HumanMessage(content="edited")]},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.clean_root(),
        replacement_plan=plan,
    )
    selections.clear()

    restored = prepared.replacement_plan

    assert isinstance(restored, EditReplacementPlan)
    assert restored is plan
    assert restored.human_message_update.resolved_selections is resolved_selections
    assert restored.human_message_update.resolved_selections.selections == (
        expected_selections
    )
    assert restored.generated_context_drafts == (draft,)
    assert restored.generated_context_drafts[0] is draft
    materialized_again = prepared.replacement_plan
    assert materialized_again is restored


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


async def test_answered_regeneration_settlement_loads_only_exact_assistant(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "prepared target"),
            (ChatMessageRole.ai, "prepared answer"),
        ],
    )

    async def reject_freshness_query(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("settlement must trust retained-run ownership")

    monkeypatch.setattr(
        ChatRepository,
        "get_latest_visible_message",
        reject_freshness_query,
    )
    monkeypatch.setattr(
        ChatRepository,
        "get_latest_human_message",
        reject_freshness_query,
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
        await session.flush()
        assert await session.get(ChatMessage, assistant_id) is None

    async with session_factory() as session:
        assert await session.get(ChatMessage, assistant_id) is not None


async def test_unanswered_regeneration_settlement_reads_no_transcript(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    [human_id] = await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "prepared target")],
    )

    async def reject_transcript_query(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("unanswered settlement must not query the transcript")

    monkeypatch.setattr(
        ChatRepository,
        "list_messages_by_ids",
        reject_transcript_query,
    )
    async with session_factory() as session:
        await apply_replacement_plan(
            repository=ChatRepository(session),
            thread_id=thread_id,
            replacement_plan=UnansweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=await _turn_id(session, human_id),
            ),
        )


@pytest.mark.parametrize(
    "mismatched_identity",
    ["human_message_id", "turn_id"],
)
def test_prepared_run_rejects_each_replacement_identity_mismatch(
    mismatched_identity: str,
) -> None:
    human_message_id = uuid4()
    turn_id = uuid4()
    plan = EditReplacementPlan(
        human_message_id=(
            uuid4() if mismatched_identity == "human_message_id" else human_message_id
        ),
        turn_id=uuid4() if mismatched_identity == "turn_id" else turn_id,
        delete_message_ids=(),
        human_message_update=ChatMessageUpdatePlan(
            content="edited",
            resolved_selections=ResolvedEditSelections(
                selections=(),
                selection_was_explicit=False,
            ),
            turn_context=snapshot_from_generated_context(
                selections=(),
                generated_context_drafts=(),
                prior_last_announced_reading_position=None,
            ),
        ),
    )

    with pytest.raises(
        ValueError,
        match="Prepared replacement identity does not match the run snapshot",
    ):
        PreparedChatRun(
            thread_id=uuid4(),
            human_message_id=human_message_id,
            turn_id=turn_id,
            agent_input={"messages": [HumanMessage(content="edited")]},
            context=_prepared_pdf_chat_context(project_id=uuid4()),
            canonical_base=CanonicalRunBase.clean_root(),
            replacement_plan=plan,
        )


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

    def record_reconciliation(
        self: DocumentChatAnchorService,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelectionSnapshot],
        existing: Sequence[DocumentChatAnchor],
    ) -> None:
        del self, human_message, existing
        reconciled_selections.append(selections)

    monkeypatch.setattr(
        DocumentChatAnchorService,
        "stage_submitted_selection_anchor_reconciliation",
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
    assert message.metadata_json == (
        {
            "message_schema_version": 1,
            "selections": [
                selection.to_metadata() for selection in admitted_selections
            ],
        }
        if admitted_selections
        else None
    )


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

    def reject_reconciliation(
        self: DocumentChatAnchorService,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelectionSnapshot],
        existing: Sequence[DocumentChatAnchor],
    ) -> None:
        del self, human_message, selections, existing
        raise AssertionError("Omitted edit selections must not reconcile anchors.")

    monkeypatch.setattr(
        DocumentChatAnchorService,
        "stage_submitted_selection_anchor_reconciliation",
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
        staged_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == human_message_id
            )
        )
        assert staged_turn_context is not None
        assert [
            selection["text"] for selection in staged_turn_context["selections"]
        ] == ["replacement zero", "replacement one"]
        await session.rollback()

    async with session_factory() as session:
        message = await session.get(ChatMessage, human_message_id)
        anchor = await session.get(DocumentChatAnchor, original_anchor_id)

        assert message is not None
        assert message.content == "original prompt"
        assert message.metadata_json == _selection_metadata(
            _selection(document_id, text="original selection")
        )
        assert (
            await session.scalar(
                select(ChatMessage.turn_context_json).where(
                    ChatMessage.id == human_message_id
                )
            )
            is None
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
