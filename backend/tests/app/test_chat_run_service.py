from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.run_service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument


class _FakeGraph:
    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages
        self.updates: list[tuple[dict[str, Any], dict[str, Any]]] = []

    async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(values={"messages": self.messages})

    async def aupdate_state(
        self,
        config: dict[str, Any],
        values: dict[str, Any],
    ) -> None:
        self.updates.append((config, values))


async def _seed_thread(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    project_id: UUID | None = None,
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        if project_id is None:
            project = Project(name=f"Project {uuid4()}")
            session.add(project)
            await session.flush()
            project_id = UUID(str(project.id))
        thread = await ChatRepository(session).create_thread(
            project_id=project_id,
            title=None,
        )
        await session.commit()
        return project_id, UUID(str(thread.id))


async def _seed_project_with_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, UUID]:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Scoped document",
            original_filename="scoped.pdf",
            content_type="application/pdf",
            file_size=1,
            checksum_sha256=uuid4().hex,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.flush()
        session.add(
            ProjectDocument(
                project_id=project.id,
                document_id=document.id,
            )
        )
        await session.commit()
        return UUID(str(project.id)), UUID(str(document.id))


async def _seed_messages(
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
    messages: list[tuple[ChatMessageRole, str]],
    *,
    metadata_by_index: dict[int, dict[str, Any] | None] | None = None,
) -> list[UUID]:
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    message_ids: list[UUID] = []
    async with session_factory() as session:
        for index, (role, content) in enumerate(messages):
            message_id = uuid4()
            message_ids.append(message_id)
            session.add(
                ChatMessage(
                    id=message_id,
                    thread_id=thread_id,
                    role=role,
                    content=content,
                    metadata_json=(metadata_by_index or {}).get(index),
                    created_at=base_time + timedelta(seconds=index),
                    updated_at=base_time + timedelta(seconds=index),
                )
            )
        await session.commit()
    return message_ids


def _service_request(graph: _FakeGraph | None = None) -> SimpleNamespace:
    app = FastAPI()
    if graph is not None:
        app.state.pdf_chat_graph = graph
    return SimpleNamespace(app=app)


async def test_prepare_new_run_creates_human_message_and_prepared_run(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, document_id = await _seed_project_with_document(session_factory)
    _, thread_id = await _seed_thread(
        session_factory,
        project_id=project_id,
    )
    message_id = uuid4()
    selection = {
        "document_id": str(document_id),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request()).prepare_new_run(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Explain the proof",
                message_id=message_id,
                selection=selection,
                currentPdfName="paper.pdf",
                currentPdfDocumentId=str(document_id),
            ),
        )

    assert prepared.thread_id == thread_id
    assert prepared.human_message_id == message_id
    assert prepared.title_text == "Explain the proof"
    assert prepared.context["project_id"] == str(project_id)
    assert prepared.context["selection"] == selection
    assert prepared.context["currentPdfName"] == "paper.pdf"
    assert prepared.context["currentPdfDocumentId"] == str(document_id)
    assert len(prepared.graph_input["messages"]) == 1
    graph_message = prepared.graph_input["messages"][0]
    assert isinstance(graph_message, HumanMessage)
    assert graph_message.id == str(message_id)
    assert graph_message.content == "Explain the proof"

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.title == "Explain the proof"
    assert [(message.id, message.role, message.content) for message in messages] == [
        (message_id, ChatMessageRole.human, "Explain the proof")
    ]
    assert messages[0].metadata_json == {"selection": selection}


async def test_prepare_rerun_rejects_non_latest_assistant_response(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    message_ids = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_rerun(
                thread_id=thread_id,
                assistant_message_id=message_ids[1],
                payload=ChatRerunRequest(),
            )

    assert exc_info.value.status_code == 409
    assert "latest assistant" in exc_info.value.detail


async def test_prepare_edit_rejects_wrong_role_or_non_latest_human_message(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    message_ids = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second question"),
            (ChatMessageRole.ai, "second answer"),
        ],
    )

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_edit(
                thread_id=thread_id,
                human_message_id=message_ids[1],
                payload=ChatEditRequest(message="wrong role"),
            )
    assert exc_info.value.status_code == 409
    assert "not a user message" in exc_info.value.detail

    async with session_factory() as session:
        with pytest.raises(HTTPException) as exc_info:
            await ChatRunService(session, _service_request()).prepare_edit(
                thread_id=thread_id,
                human_message_id=message_ids[0],
                payload=ChatEditRequest(message="old human"),
            )
    assert exc_info.value.status_code == 409
    assert "latest user message" in exc_info.value.detail


async def test_prepare_rerun_deletes_assistant_and_adds_missing_graph_human(
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    graph = _FakeGraph(messages=[])
    caplog.set_level("WARNING", logger="app.chat.run_service")

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request(graph)).prepare_rerun(
            thread_id=thread_id,
            assistant_message_id=assistant_id,
            payload=ChatRerunRequest(),
        )

    assert prepared.human_message_id == human_id
    assert prepared.graph_input == {"messages": []}
    assert "did not contain human message" in caplog.text
    assert len(graph.updates) == 1
    _, values = graph.updates[0]
    assert len(values["messages"]) == 1
    graph_message = values["messages"][0]
    assert isinstance(graph_message, HumanMessage)
    assert graph_message.id == str(human_id)
    assert graph_message.content == "question"

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "question")
    ]


async def test_prepare_rerun_selection_context_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    _, preserved_thread_id = await _seed_thread(session_factory)
    preserved_human_id, preserved_assistant_id = await _seed_messages(
        session_factory,
        preserved_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_graph = _FakeGraph(
        messages=[
            HumanMessage(content="question", id=str(preserved_human_id)),
            AIMessage(content="answer", id=str(preserved_assistant_id)),
        ]
    )

    async with session_factory() as session:
        preserved = await ChatRunService(
            session, _service_request(preserved_graph)
        ).prepare_rerun(
            thread_id=preserved_thread_id,
            assistant_message_id=preserved_assistant_id,
            payload=ChatRerunRequest(),
        )

    assert preserved.context["selection"] == selection

    _, cleared_thread_id = await _seed_thread(session_factory)
    cleared_human_id, cleared_assistant_id = await _seed_messages(
        session_factory,
        cleared_thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_graph = _FakeGraph(
        messages=[
            HumanMessage(content="question", id=str(cleared_human_id)),
            AIMessage(content="answer", id=str(cleared_assistant_id)),
        ]
    )

    async with session_factory() as session:
        cleared = await ChatRunService(
            session, _service_request(cleared_graph)
        ).prepare_rerun(
            thread_id=cleared_thread_id,
            assistant_message_id=cleared_assistant_id,
            payload=ChatRerunRequest(selection=None),
        )

    assert cleared.context["selection"] is None


async def test_prepare_edit_updates_human_deletes_following_and_prunes_graph(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await _seed_thread(session_factory)
    human_id, assistant_id = await _seed_messages(
        session_factory,
        thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
    )
    graph = _FakeGraph(
        messages=[
            HumanMessage(content="old question", id=str(human_id)),
            AIMessage(content="old answer", id=str(assistant_id)),
        ]
    )

    async with session_factory() as session:
        prepared = await ChatRunService(session, _service_request(graph)).prepare_edit(
            thread_id=thread_id,
            human_message_id=human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert prepared.human_message_id == human_id
    assert prepared.title_text == "new question"
    assert prepared.graph_input == {"messages": []}
    assert len(graph.updates) == 1
    _, values = graph.updates[0]
    assert len(values["messages"]) == 2
    replacement, removal = values["messages"]
    assert isinstance(replacement, HumanMessage)
    assert replacement.id == str(human_id)
    assert replacement.content == "new question"
    assert removal.type == "remove"
    assert removal.id == str(assistant_id)

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert [(message.id, message.role, message.content) for message in messages] == [
        (human_id, ChatMessageRole.human, "new question")
    ]


async def test_prepare_edit_selection_metadata_preserves_omitted_and_clears_explicit_none(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    selection = {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    _, preserved_thread_id = await _seed_thread(session_factory)
    preserved_human_id, preserved_assistant_id = await _seed_messages(
        session_factory,
        preserved_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    preserved_graph = _FakeGraph(
        messages=[
            HumanMessage(content="old question", id=str(preserved_human_id)),
            AIMessage(content="old answer", id=str(preserved_assistant_id)),
        ]
    )

    async with session_factory() as session:
        preserved = await ChatRunService(
            session, _service_request(preserved_graph)
        ).prepare_edit(
            thread_id=preserved_thread_id,
            human_message_id=preserved_human_id,
            payload=ChatEditRequest(message="new question"),
        )

    assert preserved.context["selection"] == selection
    async with session_factory() as session:
        preserved_messages = await ChatRepository(session).list_messages(
            preserved_thread_id
        )
    assert preserved_messages[0].metadata_json == {"selection": selection}

    _, cleared_thread_id = await _seed_thread(session_factory)
    cleared_human_id, cleared_assistant_id = await _seed_messages(
        session_factory,
        cleared_thread_id,
        [
            (ChatMessageRole.human, "old question"),
            (ChatMessageRole.ai, "old answer"),
        ],
        metadata_by_index={0: {"selection": selection}},
    )
    cleared_graph = _FakeGraph(
        messages=[
            HumanMessage(content="old question", id=str(cleared_human_id)),
            AIMessage(content="old answer", id=str(cleared_assistant_id)),
        ]
    )

    async with session_factory() as session:
        cleared = await ChatRunService(
            session, _service_request(cleared_graph)
        ).prepare_edit(
            thread_id=cleared_thread_id,
            human_message_id=cleared_human_id,
            payload=ChatEditRequest(message="new question", selection=None),
        )

    assert cleared.context["selection"] is None
    async with session_factory() as session:
        cleared_messages = await ChatRepository(session).list_messages(
            cleared_thread_id
        )
    assert cleared_messages[0].metadata_json is None
