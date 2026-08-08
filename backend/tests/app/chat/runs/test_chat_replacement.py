from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.message_metadata_types import (
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.context.selection_types import (
    ChatSelection,
    chat_selection_to_storage_v1,
    chat_selections_from_storage_v1,
)
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextMessage,
    snapshot_from_turn_context,
)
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
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory
from tests.app.chat_selection_helpers import admitted_chat_selection
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context


def _selection(document_id: UUID, *, text: str) -> ChatSelection:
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


def _selection_metadata(selection: ChatSelection) -> dict[str, object]:
    return {
        "message_schema_version": CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
        "selections": [chat_selection_to_storage_v1(selection)],
    }


def _turn_context(
    selections: Sequence[ChatSelection],
    *,
    content: str = "",
):
    inputs = TurnContextBuildInputs(
        selections=selections,
        current_pdf=CurrentPdfContext(),
    )
    messages = (TurnContextMessage(content=content),) if content else ()
    return snapshot_from_turn_context(
        inputs=inputs,
        messages=messages,
        prior_announced_position=None,
    )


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
            DocumentChatAnchorRepository(session)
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
    metadata_json: dict[str, object] | None,
) -> EditReplacementPlan:
    turn_id = uuid4()
    selections = (
        tuple(
            chat_selections_from_storage_v1(
                metadata_json["selections"],
                require_non_empty=True,
            )
        )
        if metadata_json is not None and "selections" in metadata_json
        else ()
    )
    return EditReplacementPlan(
        human_message_id=human_message_id,
        turn_id=turn_id,
        delete_message_ids=(),
        human_message_update=ChatMessageUpdatePlan(
            content="edited prompt",
            selections=selections,
            turn_context=_turn_context(selections),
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
            message.id
            for message in await list_persisted_chat_messages(
                session, answered_thread_id
            )
        ] == [answered_human_id]
        assert [
            message.id
            for message in await list_persisted_chat_messages(
                session, unanswered_thread_id
            )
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
            message.id
            for message in await list_persisted_chat_messages(session, thread_id)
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
            selections=(),
            turn_context=_turn_context(()),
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
        selections: Sequence[ChatSelection],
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
        stable_before = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )
        assert stable_before is not None
        stable_snapshot = (
            stable_before.id,
            stable_before.document_id,
            stable_before.selected_text,
            stable_before.pages_json,
        )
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
        stable_after = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )

        assert anchor is not None
        assert anchor.source == DocumentChatAnchorSource.submitted_selection
        assert anchor.selection_index == 0
        assert anchor.selected_text == "original selection"
        assert message is not None
        assert message.metadata_json == _selection_metadata(original_selection)
        assert stable_after is not None
        assert (
            stable_after.id,
            stable_after.document_id,
            stable_after.selected_text,
            stable_after.pages_json,
        ) == stable_snapshot
