from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.repository as chat_repository_module
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.context.generated_records import GeneratedContextInvariantError
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.projects.models import Project
from tests.app.factories import AppTestFactory


async def _seed_thread(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        session.add(project)
        await session.flush()
        thread = await ChatRepository(session).create_thread(
            project_id=UUID(str(project.id)),
            title="Repository test",
        )
        await session.commit()
        return UUID(str(project.id)), UUID(str(thread.id))


async def test_fork_clones_generated_context_after_its_visible_owner(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, source_thread_id = await app_factory.create_thread(
        project_id=project_id,
        title="Fork source",
    )
    first_turn_id = uuid4()
    first_human_id = uuid4()
    first_assistant_id = uuid4()
    second_turn_id = uuid4()
    second_human_id = uuid4()
    second_assistant_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        assert source_thread is not None

        first_human = await repository.create_message(
            thread_id=source_thread_id,
            role=ChatMessageRole.human,
            content="First question",
            message_id=first_human_id,
            turn_id=first_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=source_thread_id,
            human_message_id=first_human_id,
            turn_id=first_turn_id,
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>prefix context</active_selection>",
                    metadata_json={"selection": _selection("prefix context")},
                )
            ],
        )
        first_assistant = await repository.create_message(
            thread_id=source_thread_id,
            role=ChatMessageRole.ai,
            content="First answer",
            message_id=first_assistant_id,
            turn_id=first_turn_id,
            metadata_json={
                "canonical_checkpoint": {
                    "checkpoint_id": str(uuid4()),
                    "turn_id": str(first_turn_id),
                    "producer_assistant_run_id": str(first_assistant_id),
                }
            },
        )
        await repository.create_message(
            thread_id=source_thread_id,
            role=ChatMessageRole.human,
            content="Second question",
            message_id=second_human_id,
            turn_id=second_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=source_thread_id,
            human_message_id=second_human_id,
            turn_id=second_turn_id,
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>later context</active_selection>",
                    metadata_json={"selection": _selection("later context")},
                )
            ],
        )
        await repository.create_message(
            thread_id=source_thread_id,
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

        source_rows = await repository.list_messages(source_thread_id)
        first_context = next(
            message
            for message in source_rows
            if message.context_human_message_id == first_human_id
        )
        later_context = next(
            message
            for message in source_rows
            if message.context_human_message_id == second_human_id
        )
        assert source_rows.index(first_context) < source_rows.index(first_human)

        anchor_repository = DocumentChatAnchorRepository(session)
        prefix_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=first_human_id,
            selected_text="prefix anchor",
            pages_json=[{"page_index": 0, "rects": []}],
            source_offsets_json={"start": 0, "end": 6},
            sentence_indices_json=[0],
        )
        later_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=second_human_id,
            selected_text="later anchor",
            pages_json=[{"page_index": 1, "rects": []}],
            source_offsets_json={"start": 7, "end": 12},
            sentence_indices_json=[1],
        )
        await session.commit()

        source_message_snapshot = [
            (
                str(message.id),
                str(message.thread_id),
                message.role,
                message.content,
                deepcopy(message.metadata_json),
                str(message.turn_id),
                message.is_generated_context,
                message.context_event,
                (
                    str(message.context_human_message_id)
                    if message.context_human_message_id is not None
                    else None
                ),
                message.created_at,
                message.updated_at,
            )
            for message in source_rows
        ]
        source_anchor_snapshot = sorted(
            (
                str(anchor.id),
                str(anchor.document_id),
                str(anchor.thread_id),
                str(anchor.message_id),
                anchor.source,
                anchor.selected_text,
                deepcopy(anchor.pages_json),
                deepcopy(anchor.source_offsets_json),
                deepcopy(anchor.sentence_indices_json),
                anchor.created_at,
                anchor.updated_at,
            )
            for anchor in (prefix_anchor, later_anchor)
        )

        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=first_assistant,
        )
        await session.commit()

        fork_thread_id = UUID(str(clone.thread.id))
        first_context_id = UUID(str(first_context.id))
        assert set(clone.message_id_map) == {
            first_context_id,
            first_human_id,
            first_assistant_id,
        }
        assert UUID(str(later_context.id)) not in clone.message_id_map
        assert second_human_id not in clone.message_id_map
        assert second_assistant_id not in clone.message_id_map

        fork_rows = await repository.list_messages(fork_thread_id)
        assert [message.role for message in fork_rows] == [
            ChatMessageRole.context,
            ChatMessageRole.human,
            ChatMessageRole.ai,
        ]
        fork_rows_by_id = {UUID(str(message.id)): message for message in fork_rows}
        for source_message in (first_context, first_human, first_assistant):
            source_message_id = UUID(str(source_message.id))
            copied_message = fork_rows_by_id[clone.message_id_map[source_message_id]]
            assert UUID(str(copied_message.id)) != source_message_id
            assert UUID(str(copied_message.thread_id)) == fork_thread_id
            assert copied_message.role == source_message.role
            assert copied_message.content == source_message.content
            assert copied_message.turn_id == source_message.turn_id
            assert (
                copied_message.is_generated_context
                == source_message.is_generated_context
            )
            assert copied_message.context_event == source_message.context_event
            assert copied_message.created_at == source_message.created_at
            assert copied_message.updated_at == source_message.updated_at

        copied_context = fork_rows_by_id[clone.message_id_map[first_context_id]]
        assert copied_context.metadata_json == first_context.metadata_json
        assert (
            UUID(str(copied_context.context_human_message_id))
            == clone.message_id_map[first_human_id]
        )

        copied_assistant = fork_rows_by_id[clone.message_id_map[first_assistant_id]]
        expected_assistant_metadata = deepcopy(first_assistant.metadata_json)
        assert expected_assistant_metadata is not None
        expected_assistant_metadata["canonical_checkpoint"][
            "producer_assistant_run_id"
        ] = str(clone.message_id_map[first_assistant_id])
        assert copied_assistant.metadata_json == expected_assistant_metadata
        assert [UUID(str(message.id)) for message in clone.canonical_assistants] == [
            clone.message_id_map[first_assistant_id]
        ]

        fork_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == fork_thread_id
                    )
                )
            ).all()
        )
        assert len(fork_anchors) == 1
        copied_anchor = fork_anchors[0]
        assert UUID(str(copied_anchor.id)) != UUID(str(prefix_anchor.id))
        assert UUID(str(copied_anchor.document_id)) == document_id
        assert UUID(str(copied_anchor.thread_id)) == fork_thread_id
        assert (
            UUID(str(copied_anchor.message_id)) == clone.message_id_map[first_human_id]
        )
        assert copied_anchor.source == prefix_anchor.source
        assert copied_anchor.selected_text == prefix_anchor.selected_text
        assert copied_anchor.pages_json == prefix_anchor.pages_json
        assert copied_anchor.source_offsets_json == prefix_anchor.source_offsets_json
        assert (
            copied_anchor.sentence_indices_json == prefix_anchor.sentence_indices_json
        )
        assert copied_anchor.created_at == prefix_anchor.created_at
        assert copied_anchor.updated_at == prefix_anchor.updated_at

        source_rows_after = await repository.list_messages(source_thread_id)
        assert [
            (
                str(message.id),
                str(message.thread_id),
                message.role,
                message.content,
                deepcopy(message.metadata_json),
                str(message.turn_id),
                message.is_generated_context,
                message.context_event,
                (
                    str(message.context_human_message_id)
                    if message.context_human_message_id is not None
                    else None
                ),
                message.created_at,
                message.updated_at,
            )
            for message in source_rows_after
        ] == source_message_snapshot
        source_anchors_after = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(DocumentChatAnchor.thread_id == source_thread_id)
                    .order_by(DocumentChatAnchor.created_at, DocumentChatAnchor.id)
                )
            ).all()
        )
        assert (
            sorted(
                (
                    str(anchor.id),
                    str(anchor.document_id),
                    str(anchor.thread_id),
                    str(anchor.message_id),
                    anchor.source,
                    anchor.selected_text,
                    deepcopy(anchor.pages_json),
                    deepcopy(anchor.source_offsets_json),
                    deepcopy(anchor.sentence_indices_json),
                    anchor.created_at,
                    anchor.updated_at,
                )
                for anchor in source_anchors_after
            )
            == source_anchor_snapshot
        )


async def test_caller_addressed_concurrent_creates_converge_on_one_thread(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    thread_id = uuid4()

    async def create() -> UUID:
        async with session_factory() as session:
            thread_read = await ChatRepository(session).create_or_get_thread(
                thread_id=thread_id,
                project_id=project_id,
                title="Concurrent thread",
            )
            await session.commit()
            return UUID(str(thread_read.thread.id))

    created_ids = await asyncio.gather(create(), create())

    assert created_ids == [thread_id, thread_id]
    async with session_factory() as session:
        rows = list(
            (
                await session.scalars(
                    select(ChatThread).where(ChatThread.id == thread_id)
                )
            ).all()
        )
    assert len(rows) == 1


async def test_caller_addressed_collision_does_not_swallow_other_integrity_errors(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = await app_factory.create_project()
    original_insert = chat_repository_module.dialect_upsert_insert

    class InvalidTitleInsert:
        def __init__(self, session: AsyncSession, model: type[ChatThread]) -> None:
            self._insert = original_insert(session, model)

        def values(self, **values: object):
            return self._insert.values(**{**values, "title": None})

    monkeypatch.setattr(
        chat_repository_module,
        "dialect_upsert_insert",
        InvalidTitleInsert,
    )

    async with session_factory() as session:
        with pytest.raises(IntegrityError):
            await ChatRepository(session).create_or_get_thread(
                thread_id=uuid4(),
                project_id=project_id,
                title="Valid before forced database failure",
            )


def _selection(text: str) -> dict[str, object]:
    return {
        "document_id": "doc-1",
        "pages": [{"page_index": 0, "rects": []}],
        "text": text,
    }


def _project_document_events_metadata(document_id: str) -> dict[str, object]:
    return {
        "project_document_events": [
            {
                "item": {
                    "id": document_id,
                    "title": "Paper.pdf",
                    "status": "uploaded",
                    "is_current": False,
                },
                "snapshot": {
                    "id": document_id,
                    "title": "Paper.pdf",
                    "status": "uploaded",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": None,
                    "ocr_blocks_sha256": None,
                },
            }
        ]
    }


async def test_update_thread_workspace_state_merges_metadata_without_clobbering(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    current_pdf_state = {
        "name": "Existing.pdf",
        "document_id": str(document_id),
        "page": {
            "document_id": str(document_id),
            "page_index": 6,
            "page_number": 7,
            "markdown_start_line": 11,
            "markdown_end_line": 18,
            "mapping_method": "alignment",
            "confidence": "high",
        },
    }
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {"schemaVersion": 1},
            "current_pdf_state": current_pdf_state,
            "retained": {"key": "value"},
        }
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        state = await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 7},
        )
        await session.commit()

    assert state.open_document_ids == (document_id,)
    assert state.active_document_id == document_id
    assert state.page_by_document_id == {document_id: 7}

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json == {
        "context_baseline": {"schemaVersion": 1},
        "current_pdf_state": current_pdf_state,
        "retained": {"key": "value"},
        "thread_workspace_state": {
            "schema_version": 1,
            "open_document_ids": [str(document_id)],
            "active_document_id": str(document_id),
            "page_by_document_id": {str(document_id): 7},
        },
    }


async def test_thread_current_pdf_helper_preserves_unrelated_metadata_and_deep_copies(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {"schemaVersion": 1},
            "current_pdf_state": {
                "name": "Old.pdf",
                "document_id": "doc-old",
                "page": None,
            },
            "retained": {"nested": ["original"]},
        }
        await session.commit()
        thread = await repository.reload_thread_for_metadata_mutation(thread_id)
        incoming_page = {
            "document_id": "doc-new",
            "page_index": 2,
            "page_number": 3,
        }

        repository.set_thread_current_pdf_state_if_changed(
            thread,
            current_pdf=CurrentPdfContext(
                name="New.pdf",
                document_id="doc-new",
                page=incoming_page,
            ),
        )
        incoming_page["page_number"] = 99
        await session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json == {
        "context_baseline": {"schemaVersion": 1},
        "current_pdf_state": {
            "name": "New.pdf",
            "document_id": "doc-new",
            "page": {
                "document_id": "doc-new",
                "page_index": 2,
                "page_number": 3,
            },
        },
        "retained": {"nested": ["original"]},
    }


def _empty_baseline() -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=1,
        project_documents={
            "total_count": 0,
            "rendered_count": 0,
            "truncated": False,
            "items": [],
        },
        project_document_snapshots=(),
        initial_current_pdf_name=None,
        initial_current_pdf_document_id=None,
        initial_current_pdf_page=None,
    )


async def test_metadata_mutation_reload_refreshes_a_stale_session_row(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)

    async with session_factory() as stale_session:
        repository = ChatRepository(stale_session)
        stale = await repository.get_thread_basic(thread_id)
        assert stale is not None
        assert stale.metadata_json is None

        async with session_factory() as writer_session:
            writer = await writer_session.get(ChatThread, thread_id)
            assert writer is not None
            writer.metadata_json = {"other_writer": {"preserved": True}}
            await writer_session.commit()

        thread = await repository.reload_thread_for_metadata_mutation(thread_id)
        assert thread is stale
        repository.set_thread_current_pdf_state_if_changed(
            thread,
            current_pdf=CurrentPdfContext(name="Latest.pdf", document_id="doc-latest"),
        )
        await stale_session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)
    assert persisted is not None
    assert persisted.metadata_json == {
        "other_writer": {"preserved": True},
        "current_pdf_state": {
            "name": "Latest.pdf",
            "document_id": "doc-latest",
            "page": None,
        },
    }


async def test_serialized_related_metadata_changes_roll_back_together(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {"retained": "before"}
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.reload_thread_for_metadata_mutation(thread_id)
        repository.set_thread_current_pdf_state_if_changed(
            thread,
            current_pdf=CurrentPdfContext(name="Rolled back.pdf", document_id="doc"),
        )
        repository.set_thread_context_baseline(
            thread,
            baseline=_empty_baseline(),
        )
        await session.flush()
        await session.rollback()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)
    assert persisted is not None
    assert persisted.metadata_json == {"retained": "before"}


async def test_create_message_rejects_generated_context_identity_metadata(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        with pytest.raises(ValueError, match="Unknown chat message metadata keys"):
            await repository.create_message(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<active_selection>selected text</active_selection>",
                metadata_json={
                    "generated_context": True,  # type: ignore[typeddict-unknown-key]
                    "context_event": "active_selection",
                    "human_message_id": str(human_id),
                },
            )
        await session.commit()


async def test_update_message_clears_generated_context_columns(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>selected text</active_selection>",
                    metadata_json={"selection": _selection("selected text")},
                )
            ],
        )
        message = await session.scalar(
            select(ChatMessage).where(ChatMessage.role == ChatMessageRole.context)
        )
        assert message is not None
        assert message.is_generated_context is True

        updated = await repository.update_message(
            message,
            content="plain context",
            metadata_json={"selection": None},
        )
        await session.commit()

    assert updated.is_generated_context is False
    assert updated.context_event is None
    assert updated.context_human_message_id is None


async def test_replace_context_messages_for_human_persists_generated_context_columns(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="<active_selection>selected text</active_selection>",
                    metadata_json={"selection": _selection("selected text")},
                )
            ],
        )
        message = await session.scalar(
            select(ChatMessage).where(ChatMessage.role == ChatMessageRole.context)
        )
        await session.commit()

    assert message is not None
    assert message.is_generated_context is True
    assert message.context_event == "active_selection"
    assert UUID(str(message.context_human_message_id)) == human_id


async def test_visible_message_queries_ignore_context_and_preserve_order(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, thread_id = await app_factory.create_thread()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    human_1_id = UUID("00000000-0000-0000-0000-000000000001")
    assistant_id = UUID("00000000-0000-0000-0000-000000000002")
    human_2_id = UUID("00000000-0000-0000-0000-000000000003")
    context_id = UUID("00000000-0000-0000-0000-000000000004")

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_1_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="first human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=assistant_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.ai,
                    content="assistant",
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=human_2_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="second human",
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=context_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="ignored context",
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
            ]
        )
        await session.commit()

    async def fail_list_messages(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "visible-message queries must not load the full transcript"
        )

    monkeypatch.setattr(ChatRepository, "list_messages", fail_list_messages)

    async with session_factory() as session:
        repository = ChatRepository(session)
        latest_visible = await repository.get_latest_visible_message(thread_id)
        latest_human = await repository.get_latest_human_message(thread_id)
        assert latest_visible is not None
        assert latest_human is not None

        previous_human = await repository.get_human_message_before(
            thread_id=thread_id,
            message=latest_human,
        )
        assert previous_human is not None
        following_visible = await repository.list_visible_messages_after(
            thread_id=thread_id,
            message=previous_human,
        )

    assert UUID(str(latest_visible.id)) == human_2_id
    assert UUID(str(latest_human.id)) == human_2_id
    assert UUID(str(previous_human.id)) == human_1_id
    assert [UUID(str(message.id)) for message in following_visible] == [
        assistant_id,
        human_2_id,
    ]


async def test_replace_context_messages_for_human_persists_all_literal_drafts(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    old_turn_id = uuid4()
    new_turn_id = uuid4()
    document_id = str(uuid4())
    old_draft = GeneratedContextMessageDraft(
        event="active_selection",
        content="old context",
        metadata_json={
            "selection": {
                "document_id": document_id,
                "pages": [{"page_index": 0, "rects": []}],
                "text": "old selected text",
            }
        },
    )
    drafts = (
        GeneratedContextMessageDraft(
            event="reading_position",
            content="<reading_position>Current visible page: 2</reading_position>",
            metadata_json={
                "reading_position": {
                    "current_pdf_name": "paper.pdf",
                    "document_id": document_id,
                },
                "current_pdf_page": {
                    "document_id": document_id,
                    "page_index": 1,
                    "page_number": 2,
                },
            },
        ),
        GeneratedContextMessageDraft(
            event="active_selection",
            content="<active_selection>new selected text</active_selection>",
            metadata_json={
                "selection": {
                    "document_id": document_id,
                    "text": "new selected text",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                }
            },
        ),
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=old_turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=old_turn_id,
            generated_context_drafts=(old_draft,),
        )
        await session.commit()

    async with session_factory() as session:
        await ChatRepository(session).replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=new_turn_id,
            generated_context_drafts=drafts,
        )
        await session.commit()

    async with session_factory() as session:
        messages = list(
            (
                await session.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.thread_id == thread_id)
                    .where(ChatMessage.is_generated_context.is_(True))
                    .where(ChatMessage.context_human_message_id == human_id)
                    .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
                )
            ).all()
        )

    assert [message.content for message in messages] == [
        draft.content for draft in drafts
    ]
    assert [message.metadata_json for message in messages] == [
        draft.metadata_json for draft in drafts
    ]
    assert {message.turn_id for message in messages} == {new_turn_id}
    assert all(message.is_generated_context for message in messages)
    assert [message.context_event for message in messages] == [
        "reading_position",
        "active_selection",
    ]
    assert {message.context_human_message_id for message in messages} == {human_id}


async def test_generated_context_rows_cascade_with_deleted_human_message(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    draft = GeneratedContextMessageDraft(
        event="active_selection",
        content="<active_selection>selected text</active_selection>",
        metadata_json={"selection": _selection("selected text")},
    )

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        repository = ChatRepository(session)
        human = await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=(draft,),
        )
        await session.delete(human)
        await session.commit()

    async with session_factory() as session:
        await session.execute(text("PRAGMA foreign_keys=ON"))
        messages = await ChatRepository(session).list_messages(thread_id)

    assert messages == []


async def test_list_messages_by_ids_returns_empty_for_empty_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        assert (
            await ChatRepository(session).list_messages_by_ids(
                thread_id=uuid4(),
                message_ids=[],
            )
            == []
        )


async def test_list_messages_by_ids_preserves_requested_order(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    first_id = uuid4()
    second_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="first",
            message_id=first_id,
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="second",
            message_id=second_id,
        )

        messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=[second_id, first_id],
        )

    assert [UUID(str(message.id)) for message in messages] == [second_id, first_id]


async def test_list_messages_by_ids_rejects_missing_requested_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    existing_id = uuid4()
    missing_id = uuid4()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="existing",
            message_id=existing_id,
        )

        with pytest.raises(ChatMessagesMissingError, match=str(missing_id)) as exc_info:
            await repository.list_messages_by_ids(
                thread_id=thread_id,
                message_ids=[existing_id, missing_id],
            )

    assert exc_info.value.thread_id == thread_id
    assert exc_info.value.missing_message_ids == (missing_id,)


async def test_list_generated_context_records_for_human_ignores_metadata_only_rows(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="<active_selection>selected</active_selection>",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selection",
                        "human_message_id": str(human_id),
                    },
                    is_generated_context=False,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="projected context",
                    metadata_json={"selection": _selection("selected text")},
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_generated_context_records_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
        )

    assert [record.event for record in records] == ["active_selection"]
    assert [record.metadata_json for record in records] == [
        {"selection": _selection("selected text")}
    ]


async def test_list_generated_context_records_for_human_turn_filters_in_sql(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    other_human_id = uuid4()
    source_turn_id = uuid4()
    leaked_turn_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        other_thread = await ChatRepository(session).create_thread(
            project_id=project_id,
            title="Other repository test",
        )
        other_thread_id = UUID(str(other_thread.id))
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    turn_id=source_turn_id,
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=other_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="other human",
                    turn_id=source_turn_id,
                    created_at=base_time,
                    updated_at=base_time,
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="source projected context",
                    metadata_json={"selection": _selection("source selected text")},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="failed-attempt context",
                    metadata_json={"selection": "malformed"},
                    turn_id=leaked_turn_id,
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="other-human context",
                    metadata_json={"selection": "malformed"},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=other_human_id,
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=other_thread_id,
                    role=ChatMessageRole.context,
                    content="other-thread context",
                    metadata_json={"selection": "malformed"},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=4),
                    updated_at=base_time + timedelta(seconds=4),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_generated_context_records_for_human_turn(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=source_turn_id,
        )

    assert [record.event for record in records] == ["active_selection"]
    assert [record.metadata_json for record in records] == [
        {"selection": _selection("source selected text")}
    ]


async def test_replace_context_messages_for_human_deletes_projected_rows_only(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="legacy context",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selection",
                        "human_message_id": str(human_id),
                    },
                    is_generated_context=False,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="old projected context",
                    metadata_json={"selection": _selection("old selected text")},
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        await ChatRepository(session).replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=uuid4(),
            generated_context_drafts=[
                GeneratedContextMessageDraft(
                    event="active_selection",
                    content="new context",
                    metadata_json={"selection": _selection("new selected text")},
                )
            ],
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_generated_context_records_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
        )

    assert [record.event for record in records] == ["active_selection"]
    assert [record.metadata_json for record in records] == [
        {"selection": _selection("new selected text")}
    ]

    async with session_factory() as session:
        all_context_contents = await session.scalars(
            select(ChatMessage.content)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.role == ChatMessageRole.context)
            .order_by(ChatMessage.created_at.asc())
        )

    assert list(all_context_contents) == ["legacy context", "new context"]


async def test_list_project_document_generated_context_records_rejects_null_human_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    current_human_id = uuid4()
    prior_human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=prior_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="prior human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=current_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="current human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="null human id context",
                    metadata_json=_project_document_events_metadata("doc-null"),
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=None,
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="prior human context",
                    metadata_json=_project_document_events_metadata("doc-prior"),
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=prior_human_id,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="current human context",
                    metadata_json=_project_document_events_metadata("doc-current"),
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=current_human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            GeneratedContextInvariantError,
            match="invalid generated context human message id None",
        ):
            await ChatRepository(
                session
            ).list_project_document_generated_context_records(
                thread_id=thread_id,
            )


async def test_list_project_document_generated_context_records_returns_parsed_candidates(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    current_human_id = uuid4()
    prior_human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=prior_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="prior human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=current_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="current human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="legacy metadata-only context",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "project_document_added",
                        "human_message_id": str(prior_human_id),
                    },
                    is_generated_context=False,
                    context_event="project_document_added",
                    context_human_message_id=None,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="unrelated malformed active selection",
                    metadata_json={"selection": "bad"},
                    is_generated_context=True,
                    context_event="active_selection",
                    context_human_message_id=None,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="prior human context",
                    metadata_json=_project_document_events_metadata("doc-prior"),
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=prior_human_id,
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="current human context",
                    metadata_json=_project_document_events_metadata("doc-current"),
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=current_human_id,
                    created_at=base_time + timedelta(seconds=4),
                    updated_at=base_time + timedelta(seconds=4),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_project_document_generated_context_records(
            thread_id=thread_id,
        )

    assert [record.event for record in records] == [
        "project_document_added",
        "project_document_added",
    ]
    assert [record.human_message_id for record in records] == [
        prior_human_id,
        current_human_id,
    ]
    assert [
        event["item"]["id"]
        for record in records
        for event in record.metadata_json["project_document_events"]
    ] == ["doc-prior", "doc-current"]


async def test_get_latest_reading_position_context_rejects_malformed_latest_context(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content=(
                        "<reading_position>Current visible page: 2</reading_position>"
                    ),
                    metadata_json={
                        "reading_position": {
                            "current_pdf_name": "paper.pdf",
                            "document_id": "doc-1",
                        },
                        "current_pdf_page": {
                            "document_id": "doc-1",
                            "page_index": 1,
                            "page_number": 2,
                        },
                    },
                    is_generated_context=True,
                    context_event="reading_position",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="<reading_position>bad</reading_position>",
                    metadata_json={
                        "reading_position": "bad",
                        "current_pdf_page": None,
                    },
                    is_generated_context=True,
                    context_event="reading_position",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            GeneratedContextInvariantError,
            match="metadata is malformed",
        ):
            await ChatRepository(session).get_latest_reading_position_context(thread_id)
