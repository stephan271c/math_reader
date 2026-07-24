from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

import pytest
from langchain_core.messages import SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.context.types import ChatContextBaselineInvalidError
from app.chat.runs.service import ChatRunService
from app.documents.enums import DocumentStatus
from app.projects.repository import ProjectsRepository
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_submit_command,
    chat_workspace_input,
    checkpoint_history_dependency,
)
from tests.app.chat_run_service_helpers import _FakeCheckpointHistory


async def _commit_and_complete_turn(
    session: AsyncSession, *, thread_id, turn_id
) -> None:
    await session.commit()
    await ChatRepository(session).create_message(
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="Completed answer",
        turn_id=turn_id,
    )
    await session.commit()


async def test_prepare_new_run_adds_sparse_project_document_added_context(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
    added_id = await app_factory.add_project_document(
        project_id,
        title="New Paper",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_added>" in context_message.content
    assert str(added_id) in context_message.content


async def test_ledger_backed_new_run_does_not_hydrate_malformed_historical_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    first_human_message_id = uuid4()

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="First",
                message_id=first_human_message_id,
                workspace_state=chat_workspace_input(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                ),
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>bad</project_document_added>",
                metadata_json={"project_document_events": []},
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=first_human_message_id,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )

    assert all(
        "<project_document_" not in str(message.content)
        for message in prepared.agent_input["messages"]
    )


async def test_new_baseline_does_not_hydrate_orphaned_historical_context(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="First",
            ),
        )

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_added>bad</project_document_added>",
                metadata_json={
                    "project_document_events": [
                        {
                            "snapshot": {
                                "id": str(document_id),
                                "title": "paper.pdf",
                                "status": "uploaded",
                                "checksum_sha256": None,
                                "source_pdf_sha256": None,
                                "ocr_markdown_sha256": None,
                                "ocr_blocks_sha256": None,
                            },
                            "model_status": "no_ocr_markdown",
                        }
                    ]
                },
                is_generated_context=True,
                context_event="project_document_added",
                context_human_message_id=None,
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )

    assert all(
        "<project_document_" not in str(message.content)
        for message in prepared.agent_input["messages"]
    )


async def test_prepare_new_run_omits_project_document_context_for_add_then_remove(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )

    transient_document_id = await app_factory.add_project_document(
        project_id,
        title="Transient Paper",
    )
    async with session_factory() as session:
        await ProjectsRepository(session).remove_document(
            project_id,
            transient_document_id,
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 1
    assert all(
        "<project_document_added>" not in message.content
        and "<project_document_changed>" not in message.content
        for message in prepared.agent_input["messages"]
        if isinstance(message, SystemMessage)
    )


async def test_prepare_new_run_adds_project_document_changed_context_when_ocr_ready(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )

    await app_factory.mark_ocr_ready(
        document_id,
        title="Scoped document with OCR",
    )

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=prepared.turn_id
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_changed>" in context_message.content
    assert str(document_id) in context_message.content
    assert 'status="ocr_markdown_no_rag_chunks"' in context_message.content
    assert 'status="ocr_ready"' not in context_message.content
    assert "has_ocr" not in context_message.content

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(changed_events) == 1
    assert changed_events[0].metadata_json["project_document_events"][0]["snapshot"][
        "id"
    ] == str(document_id)
    assert (
        changed_events[0].metadata_json["project_document_events"][0]["model_status"]
        == "ocr_markdown_no_rag_chunks"
    )
    assert (
        "is_current"
        not in changed_events[0].metadata_json["project_document_events"][0]
    )
    snapshot = changed_events[0].metadata_json["project_document_events"][0]["snapshot"]
    assert snapshot["id"] == str(document_id)
    assert snapshot["ocr_markdown_sha256"] is not None

    async with session_factory() as session:
        unchanged = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Anything else?"),
        )

    assert len(unchanged.agent_input["messages"]) == 1


async def test_fork_rebuilds_document_ledger_from_copied_prefix(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Document V1.pdf"
    )
    _, source_thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        first = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=source_thread_id,
            payload=chat_submit_command(message="Observe V1"),
        )
        await _commit_and_complete_turn(
            session,
            thread_id=source_thread_id,
            turn_id=first.turn_id,
        )

    await app_factory.mark_ocr_ready(
        document_id,
        title="Document V2.pdf",
        ocr_markdown="Version two OCR",
    )

    async with session_factory() as session:
        second = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=source_thread_id,
            payload=chat_submit_command(message="Observe V2"),
        )
        await _commit_and_complete_turn(
            session,
            thread_id=source_thread_id,
            turn_id=second.turn_id,
        )

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        source_messages = await repository.list_messages(source_thread_id)
        assert source_thread is not None
        first_assistant = next(
            message
            for message in source_messages
            if message.role is ChatMessageRole.ai and message.turn_id == first.turn_id
        )
        second_assistant = next(
            message
            for message in source_messages
            if message.role is ChatMessageRole.ai and message.turn_id == second.turn_id
        )
        source_ledger = source_thread.metadata_json["project_document_snapshot_ledger"]
        assert source_ledger["snapshots"][0]["title"] == "Document V2.pdf"

        earlier_fork = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=first_assistant,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={},
        )
        tip_fork = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=second_assistant,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={},
        )
        earlier_fork_id = earlier_fork.thread.id
        tip_fork_id = tip_fork.thread.id
        assert (
            tip_fork.thread.metadata_json["project_document_snapshot_ledger"]
            == source_ledger
        )
        assert (
            tip_fork.thread.metadata_json["project_document_snapshot_ledger"]
            is not source_ledger
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        earlier_thread = await repository.get_thread_basic(earlier_fork_id)
        tip_thread = await repository.get_thread_basic(tip_fork_id)
        earlier_messages = await repository.list_messages(earlier_fork_id)
        assert source_thread is not None
        assert earlier_thread is not None
        assert tip_thread is not None
        assert (
            source_thread.metadata_json["project_document_snapshot_ledger"]
            == (tip_thread.metadata_json["project_document_snapshot_ledger"])
        )
        assert (
            earlier_thread.metadata_json["project_document_snapshot_ledger"][
                "snapshots"
            ][0]["title"]
            == "Document V1.pdf"
        )
        assert not [
            message
            for message in earlier_messages
            if message.context_event == "project_document_changed"
        ]

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=earlier_fork_id,
            payload=chat_submit_command(message="Observe V2 from the fork"),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        fork_records = await repository.list_project_document_context_for_human_turn(
            thread_id=earlier_fork_id,
            human_message_id=prepared.human_message_id,
            turn_id=prepared.turn_id,
        )
        fork_thread = await repository.get_thread_basic(earlier_fork_id)

    assert [record.event for record in fork_records] == ["project_document_changed"]
    assert (
        fork_records[0].snapshot.project_document_events[0].snapshot.title
        == "Document V2.pdf"
    )
    assert fork_thread is not None
    assert (
        fork_thread.metadata_json["project_document_snapshot_ledger"]["snapshots"][0][
            "title"
        ]
        == "Document V2.pdf"
    )


async def test_prepare_new_run_adds_changed_context_for_post_baseline_added_document(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        assert thread is not None
        assert isinstance(thread.metadata_json, dict)
        frozen_baseline_metadata = deepcopy(thread.metadata_json["context_baseline"])
    added_id = await app_factory.add_project_document(
        project_id,
        title="New Pending Paper",
        status=DocumentStatus.uploaded,
        with_ocr=False,
    )

    async with session_factory() as session:
        added = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What was added?"),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=added.turn_id
        )

    assert len(added.agent_input["messages"]) == 2
    added_context = added.agent_input["messages"][0]
    assert isinstance(added_context, SystemMessage)
    assert "<project_document_added>" in added_context.content
    assert str(added_id) in added_context.content

    await app_factory.mark_ocr_ready(added_id)

    async with session_factory() as session:
        changed = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Is the new paper ready?"),
        )
        await session.commit()

    assert len(changed.agent_input["messages"]) == 2
    changed_context = changed.agent_input["messages"][0]
    assert isinstance(changed_context, SystemMessage)
    assert "<project_document_changed>" in changed_context.content
    assert str(added_id) in changed_context.content
    assert 'status="ocr_markdown_no_rag_chunks"' in changed_context.content
    assert 'status="ocr_ready"' not in changed_context.content
    assert "has_ocr" not in changed_context.content

    async with session_factory() as session:
        repository = ChatRepository(session)
        messages = await repository.list_messages(thread_id)
        thread = await repository.get_thread_basic(thread_id)
    assert thread is not None
    assert isinstance(thread.metadata_json, dict)
    assert thread.metadata_json["context_baseline"] == frozen_baseline_metadata
    assert added.context.baseline.to_metadata() == frozen_baseline_metadata
    assert changed.context.baseline.to_metadata() == frozen_baseline_metadata
    added_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_added"
    ]
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(added_events) == 1
    assert added_events[0].metadata_json["project_document_events"][0]["snapshot"][
        "id"
    ] == str(added_id)
    assert (
        added_events[0].metadata_json["project_document_events"][0]["snapshot"][
            "ocr_markdown_sha256"
        ]
        is None
    )
    assert len(changed_events) == 1
    assert changed_events[0].metadata_json["project_document_events"][0]["snapshot"][
        "id"
    ] == str(added_id)
    assert (
        changed_events[0].metadata_json["project_document_events"][0]["snapshot"][
            "ocr_markdown_sha256"
        ]
        is not None
    )


async def test_prepare_new_run_adds_changed_context_for_checksum_only_update(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )

    await app_factory.mark_ocr_ready(
        document_id,
        ocr_markdown="OCR text version one",
    )
    async with session_factory() as session:
        first_change = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Is OCR ready?"),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first_change.turn_id
        )

    assert len(first_change.agent_input["messages"]) == 2
    assert (
        "<project_document_changed>" in first_change.agent_input["messages"][0].content
    )

    await app_factory.mark_ocr_ready(
        document_id,
        ocr_markdown="OCR text version two",
    )
    async with session_factory() as session:
        second_change = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Did OCR content change?"),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=second_change.turn_id
        )

    assert len(second_change.agent_input["messages"]) == 2
    assert (
        "<project_document_changed>" in second_change.agent_input["messages"][0].content
    )

    async with session_factory() as session:
        unchanged = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="Anything else changed?"),
        )
        messages = await ChatRepository(session).list_messages(thread_id)

    assert len(unchanged.agent_input["messages"]) == 1
    changed_events = [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_changed"
    ]
    assert len(changed_events) == 2
    first_snapshot = changed_events[0].metadata_json["project_document_events"][0][
        "snapshot"
    ]
    second_snapshot = changed_events[1].metadata_json["project_document_events"][0][
        "snapshot"
    ]
    assert first_snapshot["id"] == str(document_id)
    assert second_snapshot["id"] == str(document_id)
    assert first_snapshot["status"] == second_snapshot["status"] == "ocr_ready"
    assert "has_ocr" not in first_snapshot
    assert "has_ocr" not in second_snapshot
    assert (
        first_snapshot["ocr_markdown_sha256"] != second_snapshot["ocr_markdown_sha256"]
    )


async def test_prepare_new_run_ignores_legacy_project_document_event_without_snapshot(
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
            payload=chat_submit_command(
                message="First",
            ),
        )
        await _commit_and_complete_turn(
            session, thread_id=thread_id, turn_id=first.turn_id
        )

    await app_factory.mark_ocr_ready(
        document_id,
        title="Scoped document with OCR",
    )

    async with session_factory() as session:
        session.add(
            ChatMessage(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content="<project_document_changed>legacy</project_document_changed>",
                metadata_json={
                    "generated_context": True,
                    "context_event": "project_document_changed",
                    "human_message_id": str(uuid4()),
                    "project_document": {
                        "id": str(document_id),
                        "title": "Scoped document with OCR",
                        "status": "ocr_ready",
                        "is_current": False,
                    },
                },
                turn_id=uuid4(),
            )
        )
        await session.commit()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            checkpoint_history_dependency(checkpoint_history=_FakeCheckpointHistory()),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(message="What changed?"),
        )

    assert len(prepared.agent_input["messages"]) == 2
    context_message = prepared.agent_input["messages"][0]
    assert isinstance(context_message, SystemMessage)
    assert "<project_document_changed>" in context_message.content
    assert str(document_id) in context_message.content
    assert 'status="ocr_markdown_no_rag_chunks"' in context_message.content
    assert "has_ocr" not in context_message.content


async def test_prepare_new_run_rejects_old_baseline_without_snapshots(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    old_baseline = {
        "projectDocuments": {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [
                {
                    "id": str(document_id),
                    "title": "Scoped document",
                    "status": "uploaded",
                    "is_current": False,
                }
            ],
        },
        "projectDocumentIds": [str(document_id)],
        "initialCurrentPdfName": None,
        "initialCurrentPdfPage": None,
    }
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread(thread_id)
        assert thread is not None
        thread.metadata_json = {"context_baseline": old_baseline}
        await session.commit()

    await app_factory.add_project_document(
        project_id,
        title="New Paper",
    )

    async with session_factory() as session:
        with pytest.raises(
            ChatContextBaselineInvalidError,
            match="Persisted chat context baseline metadata is invalid",
        ):
            await ChatRunService(
                session, checkpoint_history_dependency()
            ).prepare_new_run_for_streaming(
                thread_id=thread_id,
                payload=chat_submit_command(message="What changed?"),
            )

    async with session_factory() as session:
        messages = await ChatRepository(session).list_messages(thread_id)
    assert not [
        message
        for message in messages
        if message.role == ChatMessageRole.context
        and message.context_event == "project_document_added"
    ]
