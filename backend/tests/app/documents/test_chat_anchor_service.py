from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.selection_types import ChatSelection
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.models import ChatThread
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import Document, DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from tests.app.chat_message_test_support import stage_synthetic_chat_message
from tests.app.factories import AppTestFactory
from tests.app.chat_selection_helpers import admitted_chat_selection


def _selection(
    document_id: UUID,
    *,
    text: str = "selected text",
    sentence_indices: list[int] | None = None,
    source_offsets: tuple[int, int] = (2, 8),
) -> ChatSelection:
    return admitted_chat_selection(
        {
            "document_id": str(document_id),
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "sentence_indices": sentence_indices or [0],
            "source_offsets": {
                "start": source_offsets[0],
                "end": source_offsets[1],
            },
            "text": text,
        }
    )


async def _create_human_message(
    session: AsyncSession,
    *,
    thread_id: UUID,
    message_id: UUID,
) -> ChatMessage:
    return stage_synthetic_chat_message(
        session,
        message_id=message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Explain this selection",
        turn_id=None,
    )


def _service(session: AsyncSession) -> DocumentChatAnchorService:
    return DocumentChatAnchorService(DocumentChatAnchorRepository(session))


async def test_submitted_selection_anchors_preserve_repeated_document_order(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_a_id = await app_factory.create_document(title="Document A")
    document_b_id = await app_factory.create_document(title="Document B")
    await app_factory.link_document(project_id, document_a_id)
    await app_factory.link_document(project_id, document_b_id)
    human_message_id = uuid4()
    expanded_text = "Theorem 1. Expanded claim.\nProof. Complete."
    duplicate = _selection(
        document_a_id,
        text=expanded_text,
        sentence_indices=[0, 1, 2, 3],
        source_offsets=(0, len(expanded_text)),
    )

    async with session_factory() as session:
        human_message = await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        await _service(session).reconcile_for_submitted_message_selections(
            human_message=human_message,
            selections=[
                duplicate,
                duplicate,
                _selection(document_b_id, text="document B"),
                _selection(document_a_id, text="document A again"),
            ],
        )
        stored = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        document_a_list = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor)
                    .where(DocumentChatAnchor.document_id == document_a_id)
                    .where(
                        DocumentChatAnchor.source
                        == DocumentChatAnchorSource.submitted_selection
                    )
                    .order_by(DocumentChatAnchor.selection_index)
                )
            ).all()
        )
        stable = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )

    assert [anchor.selection_index for anchor in stored] == [0, 1, 2, 3]
    assert [anchor.document_id for anchor in stored] == [
        document_a_id,
        document_a_id,
        document_b_id,
        document_a_id,
    ]
    assert [anchor.selected_text for anchor in stored] == [
        expanded_text,
        expanded_text,
        "document B",
        "document A again",
    ]
    assert [anchor.selection_index for anchor in stored] == [0, 1, 2, 3]
    assert [anchor.selection_index for anchor in document_a_list] == [0, 1, 3]
    assert stored[0].id != stored[1].id
    assert stored[0].selected_text == duplicate.text
    assert stored[0].pages_json == [
        {
            "page_index": 0,
            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
        }
    ]
    assert stored[0].source_offsets_json == {"start": 0, "end": len(expanded_text)}
    assert stored[0].sentence_indices_json == [0, 1, 2, 3]

    assert stable is not None
    assert stable.document_id == document_a_id
    assert stable.message_id is None
    assert stable.selection_index is None
    assert stable.source == DocumentChatAnchorSource.thread_anchor
    assert stable.selected_text == expanded_text
    assert stable.pages_json == [
        {
            "page_index": 0,
            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
        }
    ]


async def test_thread_anchor_uses_only_first_page_and_rectangle_and_never_moves(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_a_id = await app_factory.create_document(title="First document")
    document_b_id = await app_factory.create_document(title="Later document")
    await app_factory.link_document(project_id, document_a_id)
    await app_factory.link_document(project_id, document_b_id)
    first_message_id = uuid4()
    later_message_id = uuid4()
    first = admitted_chat_selection(
        {
            "document_id": str(document_a_id),
            "pages": [
                {
                    "page_index": 4,
                    "rects": [
                        {"x0": 10, "y0": 20, "x1": 30, "y1": 40},
                        {"x0": 11, "y0": 41, "x1": 31, "y1": 50},
                    ],
                },
                {
                    "page_index": 5,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                },
            ],
            "sentence_indices": [0],
            "source_offsets": {"start": 0, "end": 5},
            "text": "x" * 100,
        }
    )

    async with session_factory() as session:
        first_message = await _create_human_message(
            session, thread_id=thread_id, message_id=first_message_id
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=first_message,
            selections=[first, _selection(document_b_id)],
        )
        await session.flush()
        stable = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )
        assert stable is not None
        stable_snapshot = (
            stable.id,
            stable.document_id,
            stable.selected_text,
            stable.pages_json,
        )

        later_message = await _create_human_message(
            session, thread_id=thread_id, message_id=later_message_id
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=later_message,
            selections=[_selection(document_b_id, text="later")],
        )
        await session.flush()
        unchanged = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )

    assert unchanged is not None
    assert (
        unchanged.id,
        unchanged.document_id,
        unchanged.selected_text,
        unchanged.pages_json,
    ) == stable_snapshot
    assert unchanged.selected_text == "x" * 80
    assert unchanged.pages_json == [
        {
            "page_index": 4,
            "rects": [{"x0": 10.0, "y0": 20.0, "x1": 30.0, "y1": 40.0}],
        }
    ]


async def test_first_later_selection_bearing_message_creates_thread_anchor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Later selection")
    await app_factory.link_document(project_id, document_id)

    async with session_factory() as session:
        empty = await _create_human_message(
            session, thread_id=thread_id, message_id=uuid4()
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=empty,
            selections=[],
        )
        assert (
            await DocumentChatAnchorRepository(session).get_thread_anchor(thread_id)
            is None
        )

        selected = await _create_human_message(
            session, thread_id=thread_id, message_id=uuid4()
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=selected,
            selections=[_selection(document_id)],
        )
        await session.flush()
        stable = await DocumentChatAnchorRepository(session).get_thread_anchor(
            thread_id
        )

    assert stable is not None
    assert stable.document_id == document_id


async def test_submitted_anchor_retains_index_after_message_is_unlinked(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Durable anchor document")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        human_message = await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        await _service(session).reconcile_for_submitted_message_selections(
            human_message=human_message,
            selections=[_selection(document_id)],
        )
        [created] = await DocumentChatAnchorRepository(
            session
        ).list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        created_id = UUID(str(created.id))
        await session.commit()

    async with session_factory() as session:
        message = await session.get(ChatMessage, human_message_id)
        assert message is not None
        await session.delete(message)
        await session.commit()

    async with session_factory() as session:
        anchor = await session.get(DocumentChatAnchor, created_id)

    assert anchor is not None
    assert anchor.message_id is None
    assert anchor.selection_index == 0


async def test_submitted_selection_unique_index_uses_message_position_not_document(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    first_document_id = await app_factory.create_document(title="First document")
    second_document_id = await app_factory.create_document(title="Second document")
    await app_factory.link_document(project_id, first_document_id)
    await app_factory.link_document(project_id, second_document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        for document_id, selected_text in (
            (first_document_id, "first"),
            (second_document_id, "different provenance, same identity"),
        ):
            session.add(
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=human_message_id,
                    selection_index=0,
                    source=DocumentChatAnchorSource.submitted_selection,
                    selected_text=selected_text,
                    pages_json=[
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                    source_offsets_json=None,
                    sentence_indices_json=None,
                )
            )

        with pytest.raises(IntegrityError):
            await session.flush()


async def test_database_allows_at_most_one_stable_anchor_per_thread(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Unique stable anchor")
    await app_factory.link_document(project_id, document_id)

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    source=DocumentChatAnchorSource.thread_anchor,
                    pages_json=[
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                )
                for _ in range(2)
            ]
        )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_document_deletion_does_not_reanchor_and_thread_deletion_cascades(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    anchored_document_id = await app_factory.create_document(title="Anchored")
    later_document_id = await app_factory.create_document(title="Later")
    await app_factory.link_document(project_id, anchored_document_id)
    await app_factory.link_document(project_id, later_document_id)
    async with session_factory() as session:
        first = await _create_human_message(
            session, thread_id=thread_id, message_id=uuid4()
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=first,
            selections=[_selection(anchored_document_id)],
        )
        later = await _create_human_message(
            session, thread_id=thread_id, message_id=uuid4()
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=later,
            selections=[_selection(later_document_id)],
        )
        await session.commit()

    async with session_factory() as session:
        result = await session.execute(
            delete(Document).where(Document.id == anchored_document_id)
        )
        assert result.rowcount == 1
        await session.commit()

    async with session_factory() as session:
        assert (
            await DocumentChatAnchorRepository(session).get_thread_anchor(thread_id)
            is None
        )
        remaining = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id
                    )
                )
            ).all()
        )
        assert len(remaining) == 1
        assert remaining[0].document_id == later_document_id
        after_deletion = await _create_human_message(
            session, thread_id=thread_id, message_id=uuid4()
        )
        await _service(session).create_for_submitted_message_selections(
            human_message=after_deletion,
            selections=[_selection(later_document_id, text="after deletion")],
        )
        await session.flush()
        assert (
            await DocumentChatAnchorRepository(session).get_thread_anchor(thread_id)
            is None
        )
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        await session.delete(thread)
        await session.commit()

    async with session_factory() as session:
        assert (
            list(
                (
                    await session.scalars(
                        select(DocumentChatAnchor).where(
                            DocumentChatAnchor.thread_id == thread_id
                        )
                    )
                ).all()
            )
            == []
        )
