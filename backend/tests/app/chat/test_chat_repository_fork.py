from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.assistant_metadata import (
    AssistantCheckpointRef,
    AssistantMessageMetadataV2,
)
from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPage
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.turn_context_snapshot import TurnContextSnapshotV1
from app.chat.context.types import PdfChatContextBaseline
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.current_pdf import should_add_new_reading_position
from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.factories import AppTestFactory


def _assistant_metadata(
    *, turn_id: UUID, assistant_id: UUID
) -> AssistantMessageMetadataV2:
    return AssistantMessageMetadataV2(
        message_schema_version=2,
        canonical_checkpoint=AssistantCheckpointRef(
            checkpoint_id=str(uuid4()),
            turn_id=turn_id,
            producer_assistant_run_id=assistant_id,
        ),
    )


def _snapshot(
    *,
    frozen: str,
    added: tuple[ProjectDocumentContextEvent, ...] = (),
    last_reading: CurrentPdfContext | None = None,
) -> TurnContextSnapshotV1:
    return TurnContextSnapshotV1(
        frozen_model_context=frozen,
        selections=(),
        project_documents_added=added,
        project_documents_changed=(),
        mentioned_statements=None,
        emitted_reading_position=None,
        last_announced_reading_position=last_reading,
    )


async def test_fork_copies_visible_prefix_snapshot_ledger_and_sparse_state(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Current.pdf"
    )
    _, source_thread_id = await app_factory.create_thread(
        project_id=project_id,
        title="Fork source",
    )
    baseline_document = ProjectDocumentSnapshot(
        id="baseline-doc",
        title="Baseline.pdf",
        status="uploaded",
        checksum_sha256="baseline",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )
    added_document = ProjectDocumentSnapshot(
        id=str(document_id),
        title="Historical Current.pdf",
        status="uploaded",
        checksum_sha256="historical",
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )
    reading = CurrentPdfContext(
        name="Historical Current.pdf",
        document_id=str(document_id),
        page=CurrentPdfPage(page_index=4, markdown_window=None),
    )
    source_human_id = uuid4()
    source_assistant_id = uuid4()
    source_turn_id = uuid4()
    second_human_id = uuid4()
    second_assistant_id = uuid4()
    second_turn_id = uuid4()
    later_human_id = uuid4()
    baseline = PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=(baseline_document,),
        initial_current_pdf=CurrentPdfContext(
            name="Baseline.pdf",
            document_id=baseline_document.id,
            page=CurrentPdfPage(page_index=0, markdown_window=None),
        ),
    )
    source_snapshot = _snapshot(
        frozen="exact historical fork bytes",
        added=(
            ProjectDocumentContextEvent(
                snapshot=added_document,
                model_status="no_ocr_markdown",
            ),
        ),
        last_reading=reading,
    )

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        assert source_thread is not None
        repository.set_thread_context_baseline(source_thread, baseline=baseline)
        repository.set_thread_project_document_snapshot_ledger(
            source_thread,
            snapshots=(baseline_document, added_document),
        )
        await repository.create_human_message(
            thread_id=source_thread_id,
            content="First question",
            message_id=source_human_id,
            turn_context=source_snapshot,
            turn_id=source_turn_id,
        )
        await repository.create_assistant_message(
            thread_id=source_thread_id,
            content="First answer",
            message_id=source_assistant_id,
            turn_id=source_turn_id,
            metadata_json=_assistant_metadata(
                turn_id=source_turn_id,
                assistant_id=source_assistant_id,
            ),
        )
        await repository.create_human_message(
            thread_id=source_thread_id,
            content="Second question",
            message_id=second_human_id,
            turn_context=_snapshot(
                frozen="second historical fork bytes",
                last_reading=reading,
            ),
            turn_id=second_turn_id,
        )
        await repository.create_assistant_message(
            thread_id=source_thread_id,
            content="Second answer",
            message_id=second_assistant_id,
            turn_id=second_turn_id,
            metadata_json=_assistant_metadata(
                turn_id=second_turn_id,
                assistant_id=second_assistant_id,
            ),
        )
        await repository.create_human_message(
            thread_id=source_thread_id,
            content="Later question",
            message_id=later_human_id,
            turn_context=_snapshot(frozen="later bytes"),
            turn_id=uuid4(),
        )
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        target = await repository.get_message(source_thread_id, second_assistant_id)
        assert source_thread is not None and target is not None
        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=target,
            open_document_ids=(document_id,),
            active_document_id=document_id,
            page_by_document_id={document_id: 5},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        await session.commit()

    async with session_factory() as session:
        repository = ChatRepository(session)
        fork_messages = await list_persisted_chat_messages(
            session,
            fork_thread_id,
            include_turn_context=True,
        )
        fork_thread = await repository.get_thread_basic(fork_thread_id)
        copied_snapshot = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == clone.message_id_map[source_human_id]
            )
        )
        source_snapshot_json = await session.scalar(
            select(ChatMessage.turn_context_json).where(
                ChatMessage.id == source_human_id
            )
        )
        copied_reading = (
            await repository.get_latest_human_turn_context_reading_position(
                fork_thread_id
            )
        )

    assert [(message.role, message.content) for message in fork_messages] == [
        (ChatMessageRole.human, "First question"),
        (ChatMessageRole.ai, "First answer"),
        (ChatMessageRole.human, "Second question"),
        (ChatMessageRole.ai, "Second answer"),
    ]
    assert later_human_id not in clone.message_id_map
    assert copied_snapshot == source_snapshot_json
    assert copied_snapshot is not source_snapshot_json
    assert copied_snapshot["frozen_model_context"] == "exact historical fork bytes"
    for source_assistant_message_id in (
        source_assistant_id,
        second_assistant_id,
    ):
        copied_assistant = next(
            message
            for message in fork_messages
            if message.id == clone.message_id_map[source_assistant_message_id]
        )
        assert copied_assistant.metadata_json is not None
        assert copied_assistant.metadata_json["canonical_checkpoint"][
            "producer_assistant_run_id"
        ] == str(clone.message_id_map[source_assistant_message_id])
    assert fork_thread is not None and isinstance(fork_thread.metadata_json, dict)
    assert fork_thread.canonical_revision == 1
    ledger = fork_thread.metadata_json["project_document_snapshot_ledger"]
    assert [snapshot["id"] for snapshot in ledger["snapshots"]] == [
        baseline_document.id,
        str(document_id),
    ]
    assert ledger["snapshots"][1]["title"] == "Historical Current.pdf"
    assert copied_reading == reading
    assert not should_add_new_reading_position(
        current_pdf=reading,
        baseline=baseline,
        latest_reading_position=copied_reading,
    )
