from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPage
from app.chat.context.types import PdfChatContextBaseline
from app.chat.context.generated_snapshots import (
    ActiveSelectionsContextSnapshot,
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
)
from app.chat.context.turn_context_snapshot import snapshot_from_generated_context
from app.chat.context.turn_context_snapshot import TurnContextSnapshotV1
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.current_pdf import should_add_new_reading_position
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from tests.app.factories import AppTestFactory
from tests.app.chat.generated_context_helpers import generated_context_draft


_SOURCE_THREAD_TITLE = "Fork source"
_SOURCE_CONTEXT_BASELINE = {
    "schemaVersion": 3,
    "projectDocumentSnapshots": [
        {
            "id": "doc-baseline",
            "title": "Baseline.pdf",
            "status": "uploaded",
            "checksum_sha256": "baseline-checksum",
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        }
    ],
    "initialCurrentPdf": {
        "name": "Baseline.pdf",
        "document_id": "doc-baseline",
        "page": {
            "page_index": 0,
            "markdown_window": None,
        },
    },
}
_SOURCE_THREAD_METADATA = {
    "durable_marker": {"value": "source"},
    "context_baseline": _SOURCE_CONTEXT_BASELINE,
    "project_document_snapshot_ledger": {
        "schema_version": 1,
        "snapshots": deepcopy(_SOURCE_CONTEXT_BASELINE["projectDocumentSnapshots"]),
    },
}


@dataclass(frozen=True, slots=True)
class _SourceGraph:
    project_id: UUID
    document_id: UUID
    thread_id: UUID
    first_turn_id: UUID
    first_human_id: UUID
    prefix_context_id: UUID
    fork_target_id: UUID
    prefix_checkpoint_id: UUID
    second_turn_id: UUID
    second_human_id: UUID
    later_context_id: UUID
    second_assistant_id: UUID
    prefix_anchor_id: UUID
    later_anchor_id: UUID


@dataclass(frozen=True, slots=True)
class _ThreadFact:
    id: UUID
    project_id: UUID
    title: str
    metadata_json: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class _MessageFact:
    id: UUID
    thread_id: UUID
    role: ChatMessageRole
    content: str
    metadata_json: dict[str, Any] | None
    turn_id: UUID | None
    is_generated_context: bool
    context_event: str | None
    context_human_message_id: UUID | None


@dataclass(frozen=True, slots=True)
class _AnchorFact:
    id: UUID
    document_id: UUID
    thread_id: UUID
    message_id: UUID | None
    selection_index: int | None
    source: DocumentChatAnchorSource
    selected_text: str | None
    pages_json: list[dict[str, Any]]
    source_offsets_json: dict[str, Any] | None
    sentence_indices_json: list[int] | None


@dataclass(frozen=True, slots=True)
class _DurableSourceFacts:
    thread: _ThreadFact
    messages: tuple[_MessageFact, ...]
    anchors: tuple[_AnchorFact, ...]


def _selection(text_value: str) -> dict[str, object]:
    return {
        "document_id": "00000000-0000-0000-0000-000000000001",
        "document_title": "Captured selection title",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "text": text_value,
    }


def _turn_context_for_drafts(
    *drafts,
    prior_last_announced_reading_position: CurrentPdfContext | None = None,
):
    selections = ()
    for draft in drafts:
        if isinstance(draft.snapshot, ActiveSelectionsContextSnapshot):
            selections = draft.snapshot.selections
    return snapshot_from_generated_context(
        selections=selections,
        generated_context_drafts=drafts,
        prior_last_announced_reading_position=prior_last_announced_reading_position,
    )


def _message_fact(message: ChatMessage) -> _MessageFact:
    return _MessageFact(
        id=UUID(str(message.id)),
        thread_id=UUID(str(message.thread_id)),
        role=message.role,
        content=message.content,
        metadata_json=deepcopy(message.metadata_json),
        turn_id=(UUID(str(message.turn_id)) if message.turn_id is not None else None),
        is_generated_context=message.is_generated_context,
        context_event=message.context_event,
        context_human_message_id=(
            UUID(str(message.context_human_message_id))
            if message.context_human_message_id is not None
            else None
        ),
    )


def _anchor_fact(anchor: DocumentChatAnchor) -> _AnchorFact:
    return _AnchorFact(
        id=UUID(str(anchor.id)),
        document_id=UUID(str(anchor.document_id)),
        thread_id=UUID(str(anchor.thread_id)),
        message_id=(
            UUID(str(anchor.message_id)) if anchor.message_id is not None else None
        ),
        selection_index=anchor.selection_index,
        source=anchor.source,
        selected_text=anchor.selected_text,
        pages_json=deepcopy(anchor.pages_json),
        source_offsets_json=deepcopy(anchor.source_offsets_json),
        sentence_indices_json=deepcopy(anchor.sentence_indices_json),
    )


async def _anchors_for_thread(
    session: AsyncSession,
    thread_id: UUID,
) -> list[DocumentChatAnchor]:
    return list(
        (
            await session.scalars(
                select(DocumentChatAnchor).where(
                    DocumentChatAnchor.thread_id == thread_id
                )
            )
        ).all()
    )


async def _durable_source_facts(
    session: AsyncSession,
    graph: _SourceGraph,
) -> _DurableSourceFacts:
    thread = await ChatRepository(session).get_thread_basic(graph.thread_id)
    assert thread is not None
    messages = list(
        (
            await session.scalars(
                select(ChatMessage).where(ChatMessage.thread_id == graph.thread_id)
            )
        ).all()
    )
    anchors = await _anchors_for_thread(session, graph.thread_id)
    return _DurableSourceFacts(
        thread=_ThreadFact(
            id=UUID(str(thread.id)),
            project_id=UUID(str(thread.project_id)),
            title=thread.title,
            metadata_json=deepcopy(thread.metadata_json),
        ),
        messages=tuple(
            _message_fact(message)
            for message in sorted(messages, key=lambda item: str(item.id))
        ),
        anchors=tuple(
            _anchor_fact(anchor)
            for anchor in sorted(anchors, key=lambda item: str(item.id))
        ),
    )


async def _create_source_graph(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> _SourceGraph:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(
        project_id=project_id,
        title=_SOURCE_THREAD_TITLE,
    )
    first_turn_id = uuid4()
    first_human_id = uuid4()
    fork_target_id = uuid4()
    prefix_checkpoint_id = uuid4()
    second_turn_id = uuid4()
    second_human_id = uuid4()
    second_assistant_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(thread_id)
        assert source_thread is not None
        source_thread.metadata_json = deepcopy(_SOURCE_THREAD_METADATA)

        prefix_draft = generated_context_draft(
            event="active_selections",
            content="<active_selections>prefix context</active_selections>",
            metadata_json={"selections": [_selection("prefix context")]},
        )
        prefix_reading_position = CurrentPdfContext(
            name="Scoped document",
            document_id=str(document_id),
            page=CurrentPdfPage(page_index=4, markdown_window=None),
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="First question",
            message_id=first_human_id,
            turn_context=_turn_context_for_drafts(
                prefix_draft,
                prior_last_announced_reading_position=prefix_reading_position,
            ),
            turn_id=first_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=first_human_id,
            turn_id=first_turn_id,
            generated_context_drafts=[prefix_draft],
        )
        later_draft = generated_context_draft(
            event="active_selections",
            content="<active_selections>later context</active_selections>",
            metadata_json={"selections": [_selection("later context")]},
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="First answer",
            message_id=fork_target_id,
            turn_id=first_turn_id,
            metadata_json={
                "canonical_checkpoint": {
                    "checkpoint_id": str(prefix_checkpoint_id),
                    "turn_id": str(first_turn_id),
                    "producer_assistant_run_id": str(fork_target_id),
                }
            },
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Second question",
            message_id=second_human_id,
            turn_context=_turn_context_for_drafts(later_draft),
            turn_id=second_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=second_human_id,
            turn_id=second_turn_id,
            generated_context_drafts=[later_draft],
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Second answer",
            message_id=second_assistant_id,
            turn_id=second_turn_id,
            metadata_json={
                "canonical_checkpoint": {
                    "checkpoint_id": str(uuid4()),
                    "turn_id": str(second_turn_id),
                    "producer_assistant_run_id": str(second_assistant_id),
                }
            },
        )

        context_ids_by_owner = {
            UUID(str(message.context_human_message_id)): UUID(str(message.id))
            for message in await repository.list_messages(thread_id)
            if message.is_generated_context
            and message.context_human_message_id is not None
        }
        assert set(context_ids_by_owner) == {first_human_id, second_human_id}

        anchor_repository = DocumentChatAnchorRepository(session)
        prefix_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=first_human_id,
            selected_text="prefix anchor",
            pages_json=[{"page_index": 0, "rects": []}],
            source_offsets_json={"start": 0, "end": 6},
            sentence_indices_json=[0],
        )
        later_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=second_human_id,
            selected_text="later anchor",
            pages_json=[{"page_index": 1, "rects": []}],
            source_offsets_json={"start": 7, "end": 12},
            sentence_indices_json=[1],
        )
        await session.commit()

        return _SourceGraph(
            project_id=project_id,
            document_id=document_id,
            thread_id=thread_id,
            first_turn_id=first_turn_id,
            first_human_id=first_human_id,
            prefix_context_id=context_ids_by_owner[first_human_id],
            fork_target_id=fork_target_id,
            prefix_checkpoint_id=prefix_checkpoint_id,
            second_turn_id=second_turn_id,
            second_human_id=second_human_id,
            later_context_id=context_ids_by_owner[second_human_id],
            second_assistant_id=second_assistant_id,
            prefix_anchor_id=UUID(str(prefix_anchor.id)),
            later_anchor_id=UUID(str(later_anchor.id)),
        )


async def test_fork_clones_dependency_safe_prefix_and_rebinds_ownership(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    graph = await _create_source_graph(session_factory, app_factory)

    async with session_factory() as session:
        assert await session.scalar(text("PRAGMA foreign_keys")) == 1
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(graph.thread_id)
        fork_target = await repository.get_message(
            graph.thread_id,
            graph.fork_target_id,
        )
        assert source_thread is not None
        assert fork_target is not None

        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=fork_target,
            open_document_ids=[graph.document_id],
            active_document_id=graph.document_id,
            page_by_document_id={graph.document_id: 5},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        assert isinstance(clone.thread.metadata_json, dict)
        copied_baseline_metadata = clone.thread.metadata_json["context_baseline"]
        assert copied_baseline_metadata == _SOURCE_CONTEXT_BASELINE
        assert copied_baseline_metadata is not _SOURCE_CONTEXT_BASELINE
        assert (
            PdfChatContextBaseline.from_metadata(copied_baseline_metadata).to_metadata()
            == _SOURCE_CONTEXT_BASELINE
        )
        assert "durable_marker" not in clone.thread.metadata_json
        assert clone.thread.metadata_json["project_document_snapshot_ledger"] == {
            "schema_version": 1,
            "snapshots": deepcopy(_SOURCE_CONTEXT_BASELINE["projectDocumentSnapshots"]),
        }
        assert set(clone.message_id_map) == {
            graph.first_human_id,
            graph.fork_target_id,
        }
        assert {
            graph.later_context_id,
            graph.second_human_id,
            graph.second_assistant_id,
        }.isdisjoint(clone.message_id_map)

        fork_rows = await repository.list_messages(fork_thread_id)
        assert tuple(_message_fact(message) for message in fork_rows) == (
            _MessageFact(
                id=clone.message_id_map[graph.first_human_id],
                thread_id=fork_thread_id,
                role=ChatMessageRole.human,
                content="First question",
                metadata_json=None,
                turn_id=graph.first_turn_id,
                is_generated_context=False,
                context_event=None,
                context_human_message_id=None,
            ),
            _MessageFact(
                id=clone.message_id_map[graph.fork_target_id],
                thread_id=fork_thread_id,
                role=ChatMessageRole.ai,
                content="First answer",
                metadata_json={
                    "canonical_checkpoint": {
                        "checkpoint_id": str(graph.prefix_checkpoint_id),
                        "turn_id": str(graph.first_turn_id),
                        "producer_assistant_run_id": str(
                            clone.message_id_map[graph.fork_target_id]
                        ),
                    }
                },
                turn_id=graph.first_turn_id,
                is_generated_context=False,
                context_event=None,
                context_human_message_id=None,
            ),
        )
        fork_anchors = await _anchors_for_thread(session, fork_thread_id)
        assert len(fork_anchors) == 1
        copied_anchor = _anchor_fact(fork_anchors[0])
        assert copied_anchor.id not in {
            graph.prefix_anchor_id,
            graph.later_anchor_id,
        }
        assert copied_anchor.document_id == graph.document_id
        assert copied_anchor.thread_id == fork_thread_id
        assert copied_anchor.message_id == clone.message_id_map[graph.first_human_id]
        assert copied_anchor.selection_index is None
        assert copied_anchor.source == DocumentChatAnchorSource.manual
        assert copied_anchor.selected_text == "prefix anchor"
        assert copied_anchor.pages_json == [{"page_index": 0, "rects": []}]
        assert copied_anchor.source_offsets_json == {"start": 0, "end": 6}
        assert copied_anchor.sentence_indices_json == [0]

        copied_reading_position = (
            await repository.get_latest_human_turn_context_reading_position(
                fork_thread_id
            )
        )
        assert copied_reading_position == CurrentPdfContext(
            name="Scoped document",
            document_id=str(graph.document_id),
            page=CurrentPdfPage(page_index=4, markdown_window=None),
        )
        assert not should_add_new_reading_position(
            current_pdf=copied_reading_position,
            baseline=PdfChatContextBaseline.from_metadata(copied_baseline_metadata),
            latest_reading_position=copied_reading_position,
        )

        await session.rollback()

    async with session_factory() as fresh_session:
        assert (
            await ChatRepository(fresh_session).get_thread_basic(fork_thread_id) is None
        )


async def test_fork_preserves_project_document_snapshot_status_and_content(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id = uuid4()
    turn_id = uuid4()
    stored_content = "frozen stored project-document content"
    metadata = {
        "project_document_events": [
            {
                "snapshot": {
                    "id": str(document_id),
                    "title": "Historical fork title.pdf",
                    "status": "uploaded",
                    "checksum_sha256": "historical-checksum",
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": None,
                    "ocr_blocks_sha256": None,
                },
                "model_status": "fully_indexed",
            }
        ]
    }
    draft = generated_context_draft(
        event="project_document_changed",
        content=stored_content,
        metadata_json=metadata,
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Question",
            message_id=human_id,
            turn_context=_turn_context_for_drafts(draft),
            turn_id=turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=(draft,),
        )
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=turn_id,
        )
        source_thread = await repository.get_thread_basic(thread_id)
        assert source_thread is not None
        source_thread.metadata_json = deepcopy(_SOURCE_THREAD_METADATA)

        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=assistant,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={},
        )
        forked_human_id = clone.message_id_map[human_id]
        added, changed = await repository.get_human_turn_context_project_documents(
            thread_id=clone.thread.id,
            human_message_id=forked_human_id,
            turn_id=turn_id,
        )
        frozen, _reading = await repository.get_human_turn_context_for_regeneration(
            thread_id=clone.thread.id,
            human_message_id=forked_human_id,
            turn_id=turn_id,
        )

    assert added == ()
    [event] = changed
    assert event.snapshot.title == "Historical fork title.pdf"
    assert event.model_status == "fully_indexed"
    snapshot = ProjectDocumentsContextSnapshot(
        event="project_document_changed", project_document_events=changed
    )
    assert 'title="Historical fork title.pdf"' in snapshot.render()
    assert 'status="fully_indexed"' in snapshot.render()
    assert frozen == stored_content


async def test_fork_preserves_mentioned_statement_snapshot_and_content(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_id = uuid4()
    turn_id = uuid4()
    stored_content = "frozen stored mentioned-statement content"
    metadata = {
        "document_id": str(document_id),
        "document_title": "Historical fork title.pdf",
        "mentioned_statements": [
            {
                "statement_index": 7,
                "name": "Historical Theorem 7",
                "reference_names": ["Lemma 6"],
                "used_by_names": ["Corollary 8"],
                "markdown_start_line": 40,
                "markdown_end_line": 44,
                "proof_markdown_start_line": 46,
                "proof_markdown_end_line": 51,
            }
        ],
    }
    draft = generated_context_draft(
        event="mentioned_statements",
        content=stored_content,
        metadata_json=metadata,
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Question",
            message_id=human_id,
            turn_context=_turn_context_for_drafts(draft),
            turn_id=turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=(draft,),
        )
        assistant = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="Answer",
            turn_id=turn_id,
        )
        source_thread = await repository.get_thread_basic(thread_id)
        assert source_thread is not None
        source_thread.metadata_json = deepcopy(_SOURCE_THREAD_METADATA)

        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=assistant,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={},
        )
        copied_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == clone.message_id_map[human_id]
            )
        )

    aggregate = TurnContextSnapshotV1.from_metadata(copied_turn_context)
    snapshot = aggregate.mentioned_statements
    assert isinstance(snapshot, MentionedStatementsContextSnapshot)
    assert snapshot.document_id == str(document_id)
    assert snapshot.document_title == "Historical fork title.pdf"
    [statement] = snapshot.mentioned_statements
    assert statement.name == "Historical Theorem 7"
    assert statement.reference_names == ("Lemma 6",)
    assert statement.used_by_names == ("Corollary 8",)
    assert 'document_title="Historical fork title.pdf"' in snapshot.render()
    assert "- Historical Theorem 7" in snapshot.render()
    assert aggregate.frozen_model_context == stored_content


async def test_fork_commit_leaves_durable_source_graph_unchanged(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    graph = await _create_source_graph(session_factory, app_factory)

    async with session_factory() as baseline_session:
        before = await _durable_source_facts(baseline_session, graph)
    assert before.thread == _ThreadFact(
        id=graph.thread_id,
        project_id=graph.project_id,
        title=_SOURCE_THREAD_TITLE,
        metadata_json=_SOURCE_THREAD_METADATA,
    )

    async with session_factory() as fork_session:
        repository = ChatRepository(fork_session)
        source_thread = await repository.get_thread_basic(graph.thread_id)
        fork_target = await repository.get_message(
            graph.thread_id,
            graph.fork_target_id,
        )
        assert source_thread is not None
        assert fork_target is not None
        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=fork_target,
            open_document_ids=[graph.document_id],
            active_document_id=graph.document_id,
            page_by_document_id={graph.document_id: 8},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        await fork_session.commit()

    async with session_factory() as fresh_session:
        repository = ChatRepository(fresh_session)
        fork_thread = await repository.get_thread_basic(fork_thread_id)
        assert fork_thread is not None
        fork_workspace = await repository.read_thread_workspace_state(fork_thread)
        after = await _durable_source_facts(fresh_session, graph)

    assert fork_workspace.open_document_ids == (graph.document_id,)
    assert fork_workspace.active_document_id == graph.document_id
    assert fork_workspace.page_by_document_id == {graph.document_id: 8}
    assert after == before


async def test_fork_copies_every_submitted_selection_index_and_payload(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    graph = await _create_source_graph(session_factory, app_factory)
    second_document_id = await app_factory.add_project_document(
        graph.project_id,
        title="second.pdf",
        with_ocr=False,
    )
    pages_by_index = [
        [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
        [{"page_index": 1, "rects": [{"x0": 5, "y0": 6, "x1": 7, "y1": 8}]}],
        [{"page_index": 2, "rects": [{"x0": 9, "y0": 10, "x1": 11, "y1": 12}]}],
    ]
    document_ids_by_index = [
        graph.document_id,
        second_document_id,
        graph.document_id,
    ]
    selections = [
        {
            **_selection(f"submitted {selection_index}"),
            "document_id": str(document_id),
            "pages": pages_by_index[selection_index],
        }
        for selection_index, document_id in enumerate(document_ids_by_index)
    ]
    plural_context = generated_context_draft(
        event="active_selections",
        content='<active_selections count="3">plural context</active_selections>',
        metadata_json={"selections": selections},
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_human = await repository.get_message(
            graph.thread_id,
            graph.first_human_id,
        )
        assert source_human is not None
        await repository.update_message(
            source_human,
            content=source_human.content,
            metadata_json={"selections": selections},
        )
        source_human.turn_context_json = dict(
            _turn_context_for_drafts(plural_context).to_metadata()
        )
        await repository.replace_context_messages_for_human(
            thread_id=graph.thread_id,
            human_message_id=graph.first_human_id,
            turn_id=graph.first_turn_id,
            generated_context_drafts=[plural_context],
        )
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=graph.thread_id,
                    message_id=graph.first_human_id,
                    selection_index=selection_index,
                    source=DocumentChatAnchorSource.submitted_selection,
                    selected_text=f"submitted {selection_index}",
                    pages_json=pages_by_index[selection_index],
                    source_offsets_json={
                        "start": selection_index * 10,
                        "end": selection_index * 10 + 5,
                    },
                    sentence_indices_json=[selection_index],
                )
                for selection_index, document_id in enumerate(document_ids_by_index)
            ]
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(graph.thread_id)
        fork_target = await repository.get_message(
            graph.thread_id,
            graph.fork_target_id,
        )
        assert source_thread is not None
        assert fork_target is not None
        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=fork_target,
            open_document_ids=[graph.document_id],
            active_document_id=graph.document_id,
            page_by_document_id={graph.document_id: 1},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        copied_messages = await repository.list_messages(fork_thread_id)
        copied_context = [
            message for message in copied_messages if message.is_generated_context
        ]
        copied_human = next(
            message
            for message in copied_messages
            if message.role is ChatMessageRole.human
        )
        assert copied_context == []
        assert copied_human.metadata_json == {"selections": selections}
        copied_turn_context = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == copied_human.id
            )
        )
        assert isinstance(copied_turn_context, dict)
        assert copied_turn_context["frozen_model_context"] == plural_context.content
        assert copied_turn_context["selections"] == selections

        copied_submitted = sorted(
            (
                anchor
                for anchor in await _anchors_for_thread(session, fork_thread_id)
                if anchor.source is DocumentChatAnchorSource.submitted_selection
            ),
            key=lambda anchor: (
                anchor.selection_index if anchor.selection_index is not None else -1
            ),
        )

        assert [anchor.selection_index for anchor in copied_submitted] == [0, 1, 2]
        assert [anchor.document_id for anchor in copied_submitted] == (
            document_ids_by_index
        )
        assert [anchor.thread_id for anchor in copied_submitted] == [
            fork_thread_id,
            fork_thread_id,
            fork_thread_id,
        ]
        assert [anchor.message_id for anchor in copied_submitted] == [
            clone.message_id_map[graph.first_human_id],
            clone.message_id_map[graph.first_human_id],
            clone.message_id_map[graph.first_human_id],
        ]
        assert [anchor.selected_text for anchor in copied_submitted] == [
            "submitted 0",
            "submitted 1",
            "submitted 2",
        ]
        assert [anchor.pages_json for anchor in copied_submitted] == pages_by_index
        assert [anchor.source_offsets_json for anchor in copied_submitted] == [
            {"start": 0, "end": 5},
            {"start": 10, "end": 15},
            {"start": 20, "end": 25},
        ]
        assert [anchor.sentence_indices_json for anchor in copied_submitted] == [
            [0],
            [1],
            [2],
        ]
