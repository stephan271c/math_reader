from __future__ import annotations

import pytest
from langchain_core.messages import SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.page_context import PageContextKey
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.repository import ChatRepository
from app.chat.runs.current_pdf import (
    ChatCurrentPdfStateInvalidError,
)
from app.chat.runs.service import ChatRunService
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_run_request,
    checkpoint_history_dependency,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory


async def _persist_assistant_for_turn(
    session: AsyncSession, *, thread_id, turn_id
) -> None:
    await ChatRepository(session).create_message(
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="Completed answer",
        turn_id=turn_id,
    )


async def test_prepare_new_run_adds_sparse_reading_position_on_page_change(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        same_page = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Still here",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=same_page.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        next_page = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Now explain this",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 1,
                    "page_number": 2,
                },
            ),
        )
        await session.commit()

    assert len(same_page.agent_input["messages"]) == 1
    assert len(next_page.agent_input["messages"]) == 2
    assert isinstance(next_page.agent_input["messages"][0], SystemMessage)
    assert (
        "You are an expert assistant"
        not in next_page.agent_input["messages"][0].content
    )
    assert "<reading_position>" in next_page.agent_input["messages"][0].content
    assert "Current visible page: 2" in next_page.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    reading_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ]
    assert len(reading_events) == 1
    assert reading_events[0].metadata_json["current_pdf_page"]["page_number"] == 2


async def test_prepare_new_run_reuses_persisted_current_pdf_state_when_omitted(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        second = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(message="Still on the same PDF"),
        )
        await session.commit()

    assert first.context["currentPdfDocumentId"] == str(document_id)
    assert second.context["currentPdfName"] == "paper.pdf"
    assert second.context["currentPdfDocumentId"] == str(document_id)
    assert second.context["currentPdfPage"] == first.context["currentPdfPage"]
    assert len(second.agent_input["messages"]) == 1

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == {
        "name": "paper.pdf",
        "document_id": str(document_id),
        "page": first.context["currentPdfPage"],
    }
    assert [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ] == []


async def test_prepare_new_run_preserves_unrelated_metadata_when_persisting_current_pdf(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    workspace_metadata = {
        "schema_version": 1,
        "open_document_ids": [str(document_id)],
        "active_document_id": str(document_id),
        "page_by_document_id": {},
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        assert thread is not None
        thread.metadata_json = {
            "retained": "metadata",
            "thread_workspace_state": workspace_metadata,
        }
        await session.commit()

    async with session_factory() as session:
        await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Open this PDF",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
        await session.commit()

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["retained"] == "metadata"
    assert thread.metadata_json["thread_workspace_state"] == workspace_metadata
    assert thread.metadata_json["current_pdf_state"] == {
        "name": "paper.pdf",
        "document_id": str(document_id),
        "page": None,
    }


async def test_prepare_new_run_rejects_unlinked_explicit_current_pdf_document_id(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    (
        _other_project_id,
        unlinked_document_id,
    ) = await app_factory.create_project_with_document(title="Other.pdf")
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    original_metadata = {
        "retained": "metadata",
        "current_pdf_state": {
            "name": "paper.pdf",
            "document_id": str(document_id),
            "page": None,
        },
    }

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        assert thread is not None
        thread.metadata_json = original_metadata.copy()
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(ChatCurrentPageInvalidError) as exc_info:
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_run_request(
                    message="Open an unlinked PDF",
                    currentPdfName="Other.pdf",
                    currentPdfDocumentId=str(unlinked_document_id),
                    currentPdfPage=None,
                ),
            )

    assert exc_info.value.details == {
        "reason": "Current PDF document is not linked to the thread project."
    }

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.metadata_json == original_metadata
    assert "context_baseline" not in thread.metadata_json
    assert messages == []


async def test_prepare_new_run_rejects_malformed_persisted_current_pdf_state_without_mutation(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, _document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    original_metadata = {
        "retained": "metadata",
        "current_pdf_state": None,
    }

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        assert thread is not None
        thread.metadata_json = original_metadata.copy()
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            ChatCurrentPdfStateInvalidError,
            match="Persisted current PDF state metadata is invalid",
        ):
            await ChatRunService(
                session,
                checkpoint_history_dependency(),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_run_request(message="Still here"),
            )

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
    assert thread is not None
    assert thread.metadata_json == original_metadata


async def test_prepare_new_run_document_only_delta_updates_state_and_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Second.pdf",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="Now this document",
                currentPdfName="Second.pdf",
                currentPdfDocumentId=str(second_document_id),
                currentPdfPage=None,
            ),
        )
        await session.commit()

    assert prepared.context["currentPdfName"] == "Second.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(second_document_id)
    assert prepared.context["currentPdfPage"] is None
    assert len(prepared.agent_input["messages"]) == 2
    assert isinstance(prepared.agent_input["messages"][0], SystemMessage)
    assert "<reading_position>" in prepared.agent_input["messages"][0].content
    assert "Current open PDF: Second.pdf" in prepared.agent_input["messages"][0].content
    assert str(second_document_id) in prepared.agent_input["messages"][0].content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    reading_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "reading_position"
    ]
    assert len(reading_events) == 1
    assert reading_events[0].metadata_json["reading_position"] == {
        "current_pdf_name": "Second.pdf",
        "document_id": str(second_document_id),
    }
    assert reading_events[0].metadata_json["current_pdf_page"] is None


async def test_prepare_new_run_rejects_explicit_current_pdf_document_page_mismatch(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="Second.pdf",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
    assert thread is not None
    assert thread.metadata_json is not None
    state_before_rejected_request = thread.metadata_json["current_pdf_state"]

    async with session_factory() as session:
        with pytest.raises(ChatCurrentPageInvalidError):
            await ChatRunService(
                session,
                checkpoint_history_dependency(
                    checkpoint_history=_FakeCheckpointHistory()
                ),
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_run_request(
                    message="Contradictory context",
                    currentPdfName="Second.pdf",
                    currentPdfDocumentId=str(document_id),
                    currentPdfPage={
                        "document_id": second_document_id,
                        "page_index": 0,
                        "page_number": 1,
                    },
                ),
            )

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == state_before_rejected_request


async def test_prepare_new_run_explicit_null_clears_current_pdf_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="First",
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
                currentPdfPage={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
        )
        await session.commit()
        await _persist_assistant_for_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        await session.commit()
    async with session_factory() as session:
        cleared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_run_request(
                message="No PDF",
                currentPdfName=None,
                currentPdfDocumentId=None,
                currentPdfPage=None,
            ),
        )
        await session.commit()

    assert cleared.context["currentPdfName"] is None
    assert cleared.context["currentPdfDocumentId"] is None
    assert cleared.context["currentPdfPage"] is None
    assert len(cleared.agent_input["messages"]) == 1

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["current_pdf_state"] == {
        "name": None,
        "document_id": None,
        "page": None,
    }


def test_current_pdf_key_derives_document_id_from_page_when_omitted() -> None:
    page = {
        "document_id": "doc-1",
        "page_index": 0,
        "page_number": 1,
    }

    assert CurrentPdfContext(page=page).key() == (
        None,
        "doc-1",
        PageContextKey("doc-1", 0, None, None, None),
    )
