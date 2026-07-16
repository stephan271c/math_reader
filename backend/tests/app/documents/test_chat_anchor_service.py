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
from app.chat.runs.message_metadata import EditSelectionCollectionKind
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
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


def _legacy_empty_rect_selection(document_id: UUID) -> SelectionInput:
    return {
        "document_id": str(document_id),
        "pages": [{"page_index": 0, "rects": []}],
        "sentence_indices": [0],
        "source_offsets": {"start": 2, "end": 8},
        "text": "legacy selection",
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


async def test_submitted_selection_anchor_is_created_once_for_saved_message(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        service = _service(session)

        first = await service.create_for_submitted_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_selection(document_id, text="first selection"),
        )
        second = await service.create_for_submitted_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_selection(document_id, text="changed selection"),
        )

        assert first is not None
        assert second is not None
        assert second.id == first.id
        assert second.selected_text == "first selection"
        anchor_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChatAnchor)
            .where(
                DocumentChatAnchor.document_id == document_id,
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == human_message_id,
            )
        )

    assert anchor_count == 1


async def test_submitted_anchor_shares_the_human_message_transaction(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Transactional Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        created = await _service(session).create_for_submitted_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_selection(document_id),
        )
        assert created is not None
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


async def test_unlinked_selection_does_not_create_submitted_anchor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Unlinked Anchor Doc")
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        created = await _service(session).create_for_submitted_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_selection(document_id),
        )
        anchor_count = await session.scalar(
            select(func.count()).select_from(DocumentChatAnchor)
        )

    assert created is None
    assert anchor_count == 0


async def test_manual_anchor_creation_stays_separate_from_submitted_uniqueness(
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

        first = await service.create_anchor(document_id=document_id, payload=payload)
        second = await service.create_anchor(document_id=document_id, payload=payload)

        assert second.id != first.id
        assert first.source == DocumentChatAnchorSource.manual
        assert second.source == DocumentChatAnchorSource.manual


async def test_submitted_selection_unique_index_rejects_duplicate_rows(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Unique Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        for selected_text in ("first", "duplicate"):
            session.add(
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=human_message_id,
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


async def test_omitted_legacy_selection_preserves_existing_submitted_anchor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Legacy Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
            source=DocumentChatAnchorSource.submitted_selection,
            selected_text="legacy selection",
            pages_json=[{"page_index": 0, "rects": []}],
            source_offsets_json={"start": 2, "end": 8},
            sentence_indices_json=[0],
        )
        session.add(anchor)
        await session.flush()
        anchor_id = UUID(str(anchor.id))

        synced = await _service(session).sync_for_replaced_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_legacy_empty_rect_selection(document_id),
            selection_collection_kind=EditSelectionCollectionKind.OMITTED,
        )

        assert synced is not None
        assert synced.id == anchor_id
        assert synced.pages[0].rects == []
        assert await session.get(DocumentChatAnchor, anchor_id) is not None


async def test_omitted_legacy_selection_without_anchor_skips_creation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Legacy No Anchor Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )

        synced = await _service(session).sync_for_replaced_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_legacy_empty_rect_selection(document_id),
            selection_collection_kind=EditSelectionCollectionKind.OMITTED,
        )
        anchor_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChatAnchor)
            .where(DocumentChatAnchor.message_id == human_message_id)
        )

        assert synced is None
        assert anchor_count == 0


async def test_explicit_invalid_selection_removes_only_submitted_anchor(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    document_id = await app_factory.create_document(title="Explicit Legacy Doc")
    await app_factory.link_document(project_id, document_id)
    human_message_id = uuid4()

    async with session_factory() as session:
        await _create_human_message(
            session,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        submitted = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
            source=DocumentChatAnchorSource.submitted_selection,
            selected_text="legacy selection",
            pages_json=[{"page_index": 0, "rects": []}],
            source_offsets_json=None,
            sentence_indices_json=None,
        )
        session.add(submitted)
        await session.flush()
        submitted_anchor_id = UUID(str(submitted.id))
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

        synced = await _service(session).sync_for_replaced_message_selection(
            project_id=project_id,
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=_legacy_empty_rect_selection(document_id),
            selection_collection_kind=EditSelectionCollectionKind.EXPLICIT_NONEMPTY,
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

        assert synced is None
        assert await session.get(DocumentChatAnchor, submitted_anchor_id) is None
        assert [UUID(str(anchor.id)) for anchor in remaining] == [manual_anchor_id]
        assert remaining[0].source is DocumentChatAnchorSource.manual
