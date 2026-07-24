from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.repository as chat_repository_module
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.context.generated_records import GeneratedContextInvariantError
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatMessagesMissingError, ChatRepository
from app.chat.thread_workspace_state import ThreadWorkspaceStateInvariantError
from app.projects.models import Project
from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.factories import AppTestFactory
from tests.app.chat.generated_context_helpers import generated_context_draft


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
        "document_id": "00000000-0000-0000-0000-000000000001",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "text": text,
    }


def _project_document_events_metadata(
    document_id: str,
    *,
    title: str = "Paper.pdf",
) -> dict[str, object]:
    return {
        "project_document_events": [
            {
                "snapshot": {
                    "id": document_id,
                    "title": title,
                    "status": "uploaded",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": None,
                    "ocr_blocks_sha256": None,
                },
                "model_status": "no_ocr_markdown",
            }
        ]
    }


async def test_update_thread_workspace_state_merges_only_workspace_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {"schemaVersion": 3},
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
        "context_baseline": {"schemaVersion": 3},
        "retained": {"key": "value"},
        "thread_workspace_state": {
            "schema_version": 1,
            "open_document_ids": [str(document_id)],
            "active_document_id": str(document_id),
            "page_by_document_id": {str(document_id): 7},
        },
    }


async def test_unchanged_workspace_updates_only_recency_without_json_rewrite(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 3},
        )
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        thread.metadata_json = {
            **thread.metadata_json,
            "retained": {"nested": ["value"]},
        }
        await session.commit()

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            repository = ChatRepository(session)
            thread = await repository.reload_thread_for_metadata_mutation(thread_id)
            original_metadata = thread.metadata_json
            original_nested = original_metadata["retained"]
            await repository.replace_thread_workspace_state(
                thread,
                open_document_ids=[document_id],
                active_document_id=document_id,
                page_by_document_id={document_id: 3},
                valid_document_ids=[document_id],
            )
            assert thread.metadata_json is original_metadata
            assert thread.metadata_json["retained"] is original_nested
            await session.commit()
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    updates = [
        statement for statement in statements if "UPDATE chat_threads" in statement
    ]
    assert len(updates) == 1
    assert "metadata_json" not in updates[0]
    assert "updated_at" in updates[0]


async def test_changed_workspace_shallow_copies_metadata_and_rolls_back_atomically(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            "retained": {"nested": ["value"]},
            "thread_workspace_state": {
                "schema_version": 1,
                "open_document_ids": [],
                "active_document_id": None,
                "page_by_document_id": {},
            },
        }
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.reload_thread_for_metadata_mutation(thread_id)
        original_metadata = thread.metadata_json
        original_nested = original_metadata["retained"]
        await repository.replace_thread_workspace_state(
            thread,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 5},
            valid_document_ids=[document_id],
        )
        assert thread.metadata_json is not original_metadata
        assert thread.metadata_json["retained"] is original_nested
        await session.flush()
        await session.rollback()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)
    assert persisted is not None
    assert persisted.metadata_json == {
        "retained": {"nested": ["value"]},
        "thread_workspace_state": {
            "schema_version": 1,
            "open_document_ids": [],
            "active_document_id": None,
            "page_by_document_id": {},
        },
    }


async def test_read_thread_workspace_state_uses_empty_legacy_default_when_absent(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        state = await repository.read_thread_workspace_state(thread)

    assert state.schema_version == 1
    assert state.open_document_ids == ()
    assert state.active_document_id is None
    assert state.page_by_document_id == {}


async def test_read_thread_workspace_state_rejects_present_undecodable_metadata(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {"thread_workspace_state": None}
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        with pytest.raises(
            ThreadWorkspaceStateInvariantError,
            match=rf"invalid for chat thread {thread_id}",
        ):
            await repository.read_thread_workspace_state(thread)


async def test_workspace_update_does_not_persist_derived_current_pdf_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document(
        title="First.pdf"
    )
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Second.pdf",
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[first_document_id, second_document_id],
            active_document_id=first_document_id,
            page_by_document_id={first_document_id: 2, second_document_id: 7},
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[first_document_id, second_document_id],
            active_document_id=second_document_id,
            page_by_document_id={first_document_id: 2, second_document_id: 7},
        )
        await session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert "current_pdf_state" not in persisted.metadata_json


def _empty_baseline() -> PdfChatContextBaseline:
    return PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=(),
        initial_current_pdf=CurrentPdfContext(
            name="Paper.pdf",
            document_id="doc",
        ),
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
        repository.set_thread_context_baseline(thread, baseline=_empty_baseline())
        await stale_session.commit()

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)
    assert persisted is not None
    assert persisted.metadata_json == {
        "other_writer": {"preserved": True},
        "context_baseline": _empty_baseline().to_metadata(),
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
                content="<active_selections>selected text</active_selections>",
                metadata_json={
                    "generated_context": True,  # type: ignore[typeddict-unknown-key]
                    "context_event": "active_selections",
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
                generated_context_draft(
                    event="active_selections",
                    content="<active_selections>selected text</active_selections>",
                    metadata_json={"selections": [_selection("selected text")]},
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
            metadata_json=None,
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
                generated_context_draft(
                    event="active_selections",
                    content="<active_selections>selected text</active_selections>",
                    metadata_json={"selections": [_selection("selected text")]},
                )
            ],
        )
        message = await session.scalar(
            select(ChatMessage).where(ChatMessage.role == ChatMessageRole.context)
        )
        await session.commit()

    assert message is not None
    assert message.is_generated_context is True
    assert message.context_event == "active_selections"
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
        visible_messages = await repository.list_visible_messages(thread_id)
        visible_tail = await repository.list_visible_messages(
            thread_id,
            from_message_id=assistant_id,
        )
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
    assert [UUID(str(message.id)) for message in visible_messages] == [
        human_1_id,
        assistant_id,
        human_2_id,
    ]
    assert [UUID(str(message.id)) for message in visible_tail] == [
        assistant_id,
        human_2_id,
    ]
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
    old_draft = generated_context_draft(
        event="active_selections",
        content="old context",
        metadata_json={
            "selections": [
                {
                    "document_id": document_id,
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                    "text": "old selected text",
                }
            ]
        },
    )
    drafts = (
        generated_context_draft(
            event="reading_position",
            content="<reading_position>Current visible page: 2</reading_position>",
            metadata_json={
                "current_pdf": {
                    "name": "paper.pdf",
                    "document_id": document_id,
                    "page": {
                        "page_index": 1,
                        "markdown_window": None,
                    },
                },
            },
        ),
        generated_context_draft(
            event="active_selections",
            content="<active_selections>new selected text</active_selections>",
            metadata_json={
                "selections": [
                    {
                        "document_id": document_id,
                        "text": "new selected text",
                        "pages": [
                            {
                                "page_index": 0,
                                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                            }
                        ],
                    }
                ]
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
        "active_selections",
    ]
    assert {message.context_human_message_id for message in messages} == {human_id}


async def test_context_replacement_and_document_ledger_rollback_together(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    turn_id = uuid4()
    old_snapshot = ProjectDocumentSnapshot(
        id="doc-ledger",
        title="Before.pdf",
        status="uploaded",
        checksum_sha256=None,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )
    old_draft = generated_context_draft(
        event="project_document_added",
        content="old frozen document context",
        metadata_json=_project_document_events_metadata(
            "doc-ledger",
            title="Before.pdf",
        ),
    )
    changed_draft = generated_context_draft(
        event="project_document_changed",
        content="changed frozen document context",
        metadata_json=_project_document_events_metadata(
            "doc-ledger",
            title="After.pdf",
        ),
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        repository.set_thread_project_document_snapshot_ledger(
            thread,
            snapshots=(old_snapshot,),
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="human",
            message_id=human_id,
            turn_id=turn_id,
        )
        await repository.create_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=(old_draft,),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
            generated_context_drafts=(changed_draft,),
        )
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        assert (
            repository.get_thread_project_document_snapshot_ledger(thread)[0].title
            == "After.pdf"
        )
        await session.rollback()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        ledger = repository.get_thread_project_document_snapshot_ledger(thread)
        frozen = await repository.list_frozen_generated_context_for_human_turn(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=turn_id,
        )

    assert ledger is not None and ledger[0].title == "Before.pdf"
    assert [(message.event, message.content) for message in frozen] == [
        ("project_document_added", "old frozen document context")
    ]


async def test_generated_context_rows_cascade_with_deleted_human_message(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()
    turn_id = uuid4()
    draft = generated_context_draft(
        event="active_selections",
        content="<active_selections>selected text</active_selections>",
        metadata_json={"selections": [_selection("selected text")]},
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
                    content="<active_selections>selected</active_selections>",
                    metadata_json={
                        "generated_context": True,
                        "context_event": "active_selections",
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
                    metadata_json={"selections": [_selection("selected text")]},
                    is_generated_context=True,
                    context_event="active_selections",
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

    assert [record.event for record in records] == ["active_selections"]
    assert [record.snapshot.to_metadata() for record in records] == [
        {"selections": [_selection("selected text")]}
    ]


async def test_list_project_document_context_for_human_turn_filters_in_sql(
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
                    metadata_json=_project_document_events_metadata("source-doc"),
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="project_document_added",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="large unrelated selection context",
                    metadata_json={"selections": "malformed and must not hydrate"},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selections",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="failed-attempt context",
                    metadata_json={"selections": "malformed"},
                    turn_id=leaked_turn_id,
                    is_generated_context=True,
                    context_event="active_selections",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=3),
                    updated_at=base_time + timedelta(seconds=3),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="other-human context",
                    metadata_json={"selections": "malformed"},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selections",
                    context_human_message_id=other_human_id,
                    created_at=base_time + timedelta(seconds=4),
                    updated_at=base_time + timedelta(seconds=4),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=other_thread_id,
                    role=ChatMessageRole.context,
                    content="other-thread context",
                    metadata_json={"selections": "malformed"},
                    turn_id=source_turn_id,
                    is_generated_context=True,
                    context_event="active_selections",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=5),
                    updated_at=base_time + timedelta(seconds=5),
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        records = await ChatRepository(
            session
        ).list_project_document_context_for_human_turn(
            thread_id=thread_id,
            human_message_id=human_id,
            turn_id=source_turn_id,
        )

    assert [record.event for record in records] == ["project_document_added"]
    assert [record.snapshot.to_metadata() for record in records] == [
        _project_document_events_metadata("source-doc")
    ]


async def test_list_frozen_generated_context_projects_content_without_metadata(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id = uuid4()
    turn_id = uuid4()
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=human_id,
                thread_id=thread_id,
                role=ChatMessageRole.human,
                content="human",
                turn_id=turn_id,
                created_at=base_time,
                updated_at=base_time,
            )
        )
        await session.flush()
        session.add_all(
            [
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="frozen selection bytes",
                    metadata_json={"selections": "large malformed legacy payload"},
                    turn_id=turn_id,
                    is_generated_context=True,
                    context_event="active_selections",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=uuid4(),
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="frozen document bytes",
                    metadata_json=_project_document_events_metadata("doc-1"),
                    turn_id=turn_id,
                    is_generated_context=True,
                    context_event="project_document_changed",
                    context_human_message_id=human_id,
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            frozen = await ChatRepository(
                session
            ).list_frozen_generated_context_for_human_turn(
                thread_id=thread_id,
                human_message_id=human_id,
                turn_id=turn_id,
            )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert [(message.event, message.content) for message in frozen] == [
        ("project_document_changed", "frozen document bytes"),
        ("active_selections", "frozen selection bytes"),
    ]
    assert len(statements) == 1
    assert "metadata_json" not in statements[0]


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
                        "context_event": "active_selections",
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
                    metadata_json={"selections": [_selection("old selected text")]},
                    is_generated_context=True,
                    context_event="active_selections",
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
                generated_context_draft(
                    event="active_selections",
                    content="new context",
                    metadata_json={"selections": [_selection("new selected text")]},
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

    assert [record.event for record in records] == ["active_selections"]
    assert [record.snapshot.to_metadata() for record in records] == [
        {"selections": [_selection("new selected text")]}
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
            match="generated context human message id is missing",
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
                    metadata_json={"selections": "bad"},
                    is_generated_context=True,
                    context_event="active_selections",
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
        event["snapshot"]["id"]
        for record in records
        for event in record.snapshot.to_metadata()["project_document_events"]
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
                        "current_pdf": {
                            "name": "paper.pdf",
                            "document_id": "doc-1",
                            "page": {
                                "page_index": 1,
                                "markdown_window": None,
                            },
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
                    metadata_json={"current_pdf": "bad"},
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
            match="metadata is undecodable",
        ):
            await ChatRepository(session).get_latest_reading_position_context(thread_id)
