from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from sqlalchemy import event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.streaming.persistence as chat_persistence
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread, ChatThreadCreationRequest
from app.chat.repository import ChatRepository
from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.replacement import AnsweredRegenerationReplacementPlan
from app.chat.runs.service import ChatRunService
from app.chat.streaming.persistence import persist_assistant_message
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.projects.models import Project
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat.agent.checkpoint_test_support import _run_turn
from tests.app.chat_selection_helpers import admitted_chat_selection
from tests.app.chat_request_helpers import (
    chat_submit_command,
    checkpoint_history_dependency,
    selection_requests,
)
from tests.app.factories import AppTestFactory


pytestmark = pytest.mark.postgres


def _factory(postgres_database) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        postgres_database.engine,
        expire_on_commit=False,
    )


def _selection(document_id: UUID) -> dict[str, object]:
    return {
        "document_id": str(document_id),
        "text": "selected theorem",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }


def _postgres_checkpointer_conninfo(postgres_database) -> str:
    return make_conninfo(
        postgres_database.url.set(drivername="postgresql").render_as_string(
            hide_password=False
        ),
        options=f"-c search_path={postgres_database.schema},public",
    )


def _pending_messages(checkpoint) -> list[BaseMessage]:
    return [
        message
        for _task_id, channel, value in checkpoint.pending_writes or ()
        if channel == "messages" and isinstance(value, list)
        for message in value
        if isinstance(message, BaseMessage)
    ]


async def test_async_postgres_checkpointer_preserves_canonical_fork_contract(
    postgres_database,
) -> None:
    source_thread_id = uuid4()
    target_thread_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()
    source_first_human_id = uuid4()
    source_first_assistant_id = uuid4()
    source_second_human_id = uuid4()
    source_second_assistant_id = uuid4()
    target_first_human_id = uuid4()
    target_first_assistant_id = uuid4()
    target_second_human_id = uuid4()
    target_second_assistant_id = uuid4()

    checkpointer_conninfo = _postgres_checkpointer_conninfo(postgres_database)
    expected_options = f"-c search_path={postgres_database.schema},public"
    assert conninfo_to_dict(checkpointer_conninfo)["options"] == expected_options
    assert "-c+search_path" not in checkpointer_conninfo

    async with AsyncPostgresSaver.from_conn_string(
        checkpointer_conninfo
    ) as checkpointer:
        await checkpointer.setup()
        history = PdfChatCheckpointHistory(checkpointer=checkpointer)

        await _run_turn(
            checkpointer,
            thread_id=str(source_thread_id),
            turn_id=str(first_turn_id),
            content="First PostgreSQL turn",
            message_id=str(source_first_human_id),
            assistant_run_id=str(source_first_assistant_id),
        )
        first_ref = await history.canonical_ref_for_completed_assistant(
            thread_id=source_thread_id,
            turn_id=first_turn_id,
            assistant_run_id=source_first_assistant_id,
        )
        await _run_turn(
            checkpointer,
            thread_id=str(source_thread_id),
            turn_id=str(second_turn_id),
            content="Second PostgreSQL turn",
            message_id=str(source_second_human_id),
            checkpoint_id=first_ref.checkpoint_id,
            assistant_run_id=str(source_second_assistant_id),
        )
        second_ref = await history.canonical_ref_for_completed_assistant(
            thread_id=source_thread_id,
            turn_id=second_turn_id,
            assistant_run_id=source_second_assistant_id,
        )

        source_config = pdf_chat_agent_config(
            str(source_thread_id),
            checkpoint_id=second_ref.checkpoint_id,
        )
        source_head = await checkpointer.aget_tuple(source_config)
        assert source_head is not None
        source_configurable = source_head.config["configurable"]
        assert source_configurable["thread_id"] == (
            f"{PDF_CHAT_CHECKPOINT_NS}:{source_thread_id}"
        )
        assert source_configurable["checkpoint_ns"] == ""
        assert source_configurable["checkpoint_id"] == second_ref.checkpoint_id
        assert {
            key: source_head.metadata[key]
            for key in (
                CHAT_THREAD_ID_METADATA_KEY,
                PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
                CHAT_TURN_ID_METADATA_KEY,
                CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
            )
        } == {
            CHAT_THREAD_ID_METADATA_KEY: str(source_thread_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
            CHAT_TURN_ID_METADATA_KEY: str(second_turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(source_second_assistant_id),
        }

        listed_ids = [
            checkpoint.config["configurable"]["checkpoint_id"]
            async for checkpoint in checkpointer.alist(
                pdf_chat_agent_config(str(source_thread_id))
            )
        ]
        assert len(listed_ids) == len(set(listed_ids))
        assert listed_ids.index(second_ref.checkpoint_id) < listed_ids.index(
            first_ref.checkpoint_id
        )

        await checkpointer.aput_writes(
            source_config,
            [
                (
                    "messages",
                    [
                        HumanMessage(
                            content="pending human",
                            id=str(source_second_human_id),
                        ),
                        AIMessage(
                            content="pending assistant",
                            id=str(source_second_assistant_id),
                        ),
                    ],
                )
            ],
            "pending-postgres-task",
        )
        copied_ref = await PdfChatCheckpointForker(
            checkpointer=checkpointer
        ).fork_thread_at_assistant_turn(
            source_thread_id=source_thread_id,
            target_thread_id=target_thread_id,
            canonical_ref=second_ref,
            message_id_map={
                source_first_human_id: target_first_human_id,
                source_first_assistant_id: target_first_assistant_id,
                source_second_human_id: target_second_human_id,
                source_second_assistant_id: target_second_assistant_id,
            },
        )

        assert copied_ref == CanonicalCheckpointRef(
            checkpoint_id=second_ref.checkpoint_id,
            turn_id=second_turn_id,
            producer_assistant_run_id=target_second_assistant_id,
        )
        copied_head = await checkpointer.aget_tuple(
            pdf_chat_agent_config(
                str(target_thread_id),
                checkpoint_id=copied_ref.checkpoint_id,
            )
        )
        assert copied_head is not None
        assert [
            (type(message), message.id) for message in _pending_messages(copied_head)
        ] == [
            (HumanMessage, str(target_second_human_id)),
            (AIMessage, str(target_second_assistant_id)),
        ]
        assert (
            await history.canonical_ref_for_completed_assistant(
                thread_id=target_thread_id,
                turn_id=second_turn_id,
                assistant_run_id=target_second_assistant_id,
            )
            == copied_ref
        )


async def test_postgres_submit_failure_rolls_back_complete_staged_turn(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    prepared_message_id: UUID | None = None
    authority = ChatMutationAuthority(factory)

    async def stage_then_fail(session: AsyncSession):
        nonlocal prepared_message_id
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Do not commit this turn",
                selections=selection_requests(_selection(document_id)),
                workspace_open_document_ids=(document_id,),
                workspace_active_document_id=document_id,
                workspace_page_by_document_id={document_id: 2},
            ),
        )
        prepared_message_id = prepared.human_message_id
        assert await session.get(ChatMessage, prepared_message_id) is not None
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentChatAnchor)
                .where(DocumentChatAnchor.message_id == prepared_message_id)
            )
            == 1
        )
        raise RuntimeError("fail after complete submit staging")

    with pytest.raises(RuntimeError, match="complete submit staging"):
        await authority.prepare_stream(
            thread_id=thread_id,
            prepare=stage_then_fail,
        )

    assert prepared_message_id is not None
    async with factory() as session:
        thread = await session.get(ChatThread, thread_id)
        messages = list(
            await session.scalars(
                select(ChatMessage).where(ChatMessage.thread_id == thread_id)
            )
        )
        anchors = list(
            await session.scalars(
                select(DocumentChatAnchor).where(
                    DocumentChatAnchor.message_id == prepared_message_id
                )
            )
        )

    assert thread is not None
    assert thread.metadata_json is None
    assert messages == []
    assert anchors == []


async def test_postgres_regeneration_replacement_is_atomic_on_constraint_failure(
    postgres_database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Anchored source")
    await app_factory.link_document(project_id, document_id)
    human_id, old_assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "canonical answer"),
        ],
    )
    selection = admitted_chat_selection(
        _selection(document_id),
        document_title="Anchored source",
    )
    turn_context_payload = dict(
        TurnContextSnapshot(
            frozen_model_context="<active_selections>durable</active_selections>",
            selections=(selection,),
            project_documents_added=(),
            project_documents_changed=(),
            mentioned_statements=None,
            emitted_reading_position=None,
            last_announced_reading_position=None,
        ).to_metadata()
    )
    anchor_id = uuid4()
    anchor_pages = [
        {
            "page_index": 0,
            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
        }
    ]
    async with factory() as session:
        human = await session.get(ChatMessage, human_id)
        old_assistant = await session.get(ChatMessage, old_assistant_id)
        assert human is not None
        assert old_assistant is not None
        assert old_assistant.turn_id is not None
        turn_id = old_assistant.turn_id
        human.turn_context_json = turn_context_payload
        session.add(
            DocumentChatAnchor(
                id=anchor_id,
                document_id=document_id,
                thread_id=thread_id,
                message_id=human_id,
                selection_index=0,
                source=DocumentChatAnchorSource.submitted_selection,
                selected_text="selected theorem",
                pages_json=anchor_pages,
                source_offsets_json={"start": 3, "end": 19},
                sentence_indices_json=[2, 5],
            )
        )
        await session.commit()

    async def fail_with_real_constraint(
        self: ChatRepository,
        **_kwargs: object,
    ) -> ChatMessage:
        self.session.add(Project(id=uuid4(), name=None))  # type: ignore[arg-type]
        await self.session.flush()
        raise AssertionError("the NOT NULL constraint should fail first")

    monkeypatch.setattr(chat_persistence, "get_session_factory", lambda: factory)
    monkeypatch.setattr(
        ChatRepository,
        "create_assistant_message",
        fail_with_real_constraint,
    )
    replacement_id = uuid4()
    with pytest.raises(IntegrityError):
        await persist_assistant_message(
            thread_id=thread_id,
            human_message_id=human_id,
            assistant_message_id=replacement_id,
            turn_id=turn_id,
            emitted_text="replacement",
            persisted_ui_parts=[],
            replacement_plan=AnsweredRegenerationReplacementPlan(
                human_message_id=human_id,
                turn_id=turn_id,
                expected_assistant_message_id=old_assistant_id,
            ),
            canonical_checkpoint=CanonicalCheckpointRef(
                checkpoint_id="replacement-checkpoint",
                turn_id=turn_id,
                producer_assistant_run_id=replacement_id,
            ),
        )

    async with factory() as session:
        messages = await list_persisted_chat_messages(
            session,
            thread_id,
            include_turn_context=True,
        )
        anchors = list(
            await session.scalars(
                select(DocumentChatAnchor).where(
                    DocumentChatAnchor.message_id == human_id
                )
            )
        )
        replacement = await session.get(ChatMessage, replacement_id)

    assert [(message.id, message.content) for message in messages] == [
        (human_id, "question"),
        (old_assistant_id, "canonical answer"),
    ]
    assert messages[0].turn_context_json == turn_context_payload
    assert replacement is None
    assert len(anchors) == 1
    [anchor] = anchors
    assert anchor.id == anchor_id
    assert anchor.document_id == document_id
    assert anchor.thread_id == thread_id
    assert anchor.message_id == human_id
    assert anchor.selection_index == 0
    assert anchor.source is DocumentChatAnchorSource.submitted_selection
    assert anchor.selected_text == "selected theorem"
    assert anchor.pages_json == anchor_pages
    assert anchor.source_offsets_json == {"start": 3, "end": 19}
    assert anchor.sentence_indices_json == [2, 5]


async def test_postgres_thread_idempotency_race_converges_without_orphan(
    postgres_database,
) -> None:
    factory = _factory(postgres_database)
    app_factory = AppTestFactory(factory)
    project_id = await app_factory.create_project()
    owner_staged = asyncio.Event()
    contender_insert_reached = asyncio.Event()
    release_owner = asyncio.Event()
    key = "postgres-concurrent-thread-key"

    async def owner() -> UUID:
        async with AsyncSession(postgres_database.engine) as session:
            result = await ChatRepository(session).create_thread_idempotently(
                project_id=project_id,
                idempotency_key=key,
                title="One thread",
            )
            created_thread_id = UUID(str(result.thread.id))
            owner_staged.set()
            await release_owner.wait()
            await session.commit()
            return created_thread_id

    async def contender() -> UUID:
        await owner_staged.wait()
        connection = await postgres_database.engine.connect()

        def observe_receipt_insert(
            _connection: object,
            _cursor: object,
            statement: str,
            _parameters: object,
            _context: object,
            _executemany: object,
        ) -> None:
            normalized = " ".join(statement.lower().split())
            if normalized.startswith("insert into chat_thread_creation_requests"):
                contender_insert_reached.set()

        event.listen(
            connection.sync_connection,
            "before_cursor_execute",
            observe_receipt_insert,
        )
        try:
            async with AsyncSession(bind=connection) as session:
                result = await ChatRepository(session).create_thread_idempotently(
                    project_id=project_id,
                    idempotency_key=key,
                    title="One thread",
                )
                created_thread_id = UUID(str(result.thread.id))
                await session.commit()
                return created_thread_id
        finally:
            event.remove(
                connection.sync_connection,
                "before_cursor_execute",
                observe_receipt_insert,
            )
            await connection.close()

    owner_task = asyncio.create_task(owner())
    contender_task = asyncio.create_task(contender())
    await contender_insert_reached.wait()
    release_owner.set()
    owner_id, contender_id = await asyncio.gather(owner_task, contender_task)

    async with factory() as session:
        thread_count = await session.scalar(
            select(func.count())
            .select_from(ChatThread)
            .where(ChatThread.project_id == project_id)
        )
        receipt_count = await session.scalar(
            select(func.count())
            .select_from(ChatThreadCreationRequest)
            .where(ChatThreadCreationRequest.project_id == project_id)
        )

    assert owner_id == contender_id
    assert thread_count == 1
    assert receipt_count == 1
