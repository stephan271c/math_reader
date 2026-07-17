from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.selection_types import SelectionInput
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentChatAnchorCreate, DocumentChatAnchorPageCreate
from app.projects.repository import ProjectsRepository
from tests.app.factories import AppTestFactory


def _selection(document_id: UUID, *, text: str = "selected text") -> SelectionInput:
    return {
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


async def _create_human_message(
    session: AsyncSession,
    *,
    thread_id: UUID,
    message_id: UUID,
) -> None:
    await ChatRepository(session).create_message(
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="Explain this selection",
        message_id=message_id,
    )


def _service(session: AsyncSession) -> DocumentChatAnchorService:
    return DocumentChatAnchorService(
        DocumentsRepository(session),
        DocumentChatAnchorRepository(session),
        ProjectsRepository(session),
    )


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
    duplicate = _selection(document_a_id, text="exact duplicate")

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        created = await _service(session).create_for_submitted_message_selections(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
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
        document_a_list = await DocumentChatAnchorRepository(session).list_chat_anchors(
            document_id=document_a_id
        )

    assert [anchor.selection_index for anchor in created] == [0, 1, 2, 3]
    assert [anchor.document_id for anchor in created] == [
        document_a_id,
        document_a_id,
        document_b_id,
        document_a_id,
    ]
    assert [anchor.selected_text for anchor in created] == [
        "exact duplicate",
        "exact duplicate",
        "document B",
        "document A again",
    ]
    assert [anchor.selection_index for anchor in stored] == [0, 1, 2, 3]
    assert [anchor.selection_index for anchor in document_a_list] == [0, 1, 3]
    assert created[0].id != created[1].id


async def test_later_member_invariant_failure_rolls_back_message_and_anchor_prefix(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    linked_document_id = await app_factory.create_document(title="Linked document")
    foreign_document_id = await app_factory.create_document(title="Foreign document")
    await app_factory.link_document(project_id, linked_document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        with pytest.raises(
            DocumentSelectionInvariantError,
            match="outside the thread project",
        ):
            await _service(session).create_for_submitted_message_selections(
                project_id=project_id,
                thread_id=thread_id,
                human_message_id=human_message_id,
                selections=[
                    _selection(linked_document_id, text="flushed prefix"),
                    _selection(foreign_document_id, text="failing member"),
                ],
            )
        flushed_prefix = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == human_message_id
                    )
                )
            ).all()
        )
        assert len(flushed_prefix) == 1
        assert flushed_prefix[0].selection_index == 0
        assert flushed_prefix[0].selected_text == "flushed prefix"
        await session.rollback()

    async with session_factory() as session:
        message = await session.get(ChatMessage, human_message_id)
        anchor_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChatAnchor)
            .where(DocumentChatAnchor.message_id == human_message_id)
        )

    assert message is None
    assert anchor_count == 0


async def test_submitted_anchor_retains_index_after_message_is_unlinked(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Durable anchor document")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        [created] = await _service(session).create_for_submitted_message_selections(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selections=[_selection(document_id)],
        )
        message = await session.get(ChatMessage, human_message_id)
        assert message is not None
        await session.delete(message)
        await session.flush()
        anchor = await session.get(DocumentChatAnchor, created.id)

        assert anchor is not None
        assert anchor.message_id is None
        assert anchor.selection_index == 0


async def test_manual_anchor_is_null_indexed_and_survives_submitted_clear(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Manual Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        service = DocumentChatAnchorService(
            DocumentsRepository(session),
            DocumentChatAnchorRepository(session),
        )
        payload = DocumentChatAnchorCreate(
            thread_id=thread_id,
            message_id=human_message_id,
            selected_text="manual selection",
            pages=[
                DocumentChatAnchorPageCreate(
                    page_index=0,
                    rects=[{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                )
            ],
        )

        manual = await service.create_anchor(document_id=document_id, payload=payload)
        await _service(session).create_for_submitted_message_selections(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selections=[_selection(document_id)],
        )
        await _service(session).replace_for_submitted_message_selections(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selections=[],
        )
        remaining = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == human_message_id
                    )
                )
            ).all()
        )

    assert manual.source == DocumentChatAnchorSource.manual
    assert manual.selection_index is None
    assert [UUID(str(anchor.id)) for anchor in remaining] == [manual.id]
    assert remaining[0].selection_index is None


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
