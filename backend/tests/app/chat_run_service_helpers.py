from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService, PreparedChatRun
from app.chat.schemas import ChatEditRequest, ChatRerunRequest
from app.documents.alignment import AlignmentIndexService
from app.documents.alignment_read_source import AlignmentRebuildSource
from app.documents.models import DocumentAlignmentPage
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
    SELECTION_ALIGNMENT_VERSION,
)
from doc_processing.selection.source_hashes import build_alignment_source_hashes


class _FakeCheckpointHistory:
    def __init__(
        self,
        *,
        after_human_checkpoint_id: str | None = "cp-after-human",
        before_human_checkpoint_id: str | None = "cp-before-human",
    ) -> None:
        self.after_human_checkpoint_id = after_human_checkpoint_id
        self.before_human_checkpoint_id = before_human_checkpoint_id
        self.after_turn_calls: list[tuple[UUID, UUID]] = []
        self.before_turn_calls: list[tuple[UUID, UUID]] = []

    async def checkpoint_after_human_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        self.after_turn_calls.append((thread_id, turn_id))
        return self.after_human_checkpoint_id

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
    ) -> str | None:
        self.before_turn_calls.append((thread_id, turn_id))
        return self.before_human_checkpoint_id


def _service_request(
    checkpoint_history: _FakeCheckpointHistory | None = None,
) -> Any:
    app = FastAPI()
    if checkpoint_history is not None:
        app.state.pdf_chat_checkpoint_history = checkpoint_history
    return type("Request", (), {"app": app})()


def _page_alignment_json(
    *,
    document_id: UUID,
    page_index: int,
    source_hashes: dict[str, str | None],
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": SELECTION_ALIGNMENT_SHARD_VERSION,
        "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
        "document_id": str(document_id),
        "page_index": page_index,
        "source_hashes": source_hashes,
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": sum(
                1 for line in lines if line.get("markdown_fragments")
            ),
        },
    }


async def _fake_rebuild_all_alignment_pages_from_source(
    self: AlignmentIndexService,
    *,
    source: AlignmentRebuildSource,
    session: AsyncSession,
    commit_on_rebuild: bool = True,
) -> bool:
    del self, commit_on_rebuild
    document_id = source.document_id
    source_hashes = build_alignment_source_hashes(
        markdown_text="line 1\nline 2\nline 3\nline 4\n",
        ocr_blocks=[],
        source_pdf=None,
    ).as_alignment_json()
    await session.execute(
        DocumentAlignmentPage.__table__.delete().where(
            DocumentAlignmentPage.document_id == document_id
        )
    )
    session.add(
        DocumentAlignmentPage(
            document_id=document_id,
            page_index=2,
            alignment_version=SELECTION_ALIGNMENT_VERSION,
            source_ocr_markdown_sha256=source_hashes["ocr_markdown_sha256"],
            source_ocr_blocks_sha256=source_hashes["ocr_blocks_sha256"],
            source_pdf_sha256=source_hashes["source_pdf_sha256"],
            pdf_line_count=1,
            mapped_line_count=1,
            markdown_start_offset=7,
            markdown_end_offset=20,
            markdown_start_line=2,
            markdown_end_line=3,
            confidence="high",
            alignment_json=_page_alignment_json(
                document_id=document_id,
                page_index=2,
                source_hashes=source_hashes,
                lines=[
                    {
                        "page_index": 2,
                        "markdown_fragments": [
                            {"markdown_offsets": {"start": 7, "end": 13}},
                            {"markdown_offsets": {"start": 14, "end": 20}},
                        ],
                    }
                ],
            ),
        )
    )
    await session.flush()
    return True


async def _fail_list_messages(
    self: ChatRepository, thread_id: UUID
) -> list[ChatMessage]:
    del self, thread_id
    raise AssertionError("list_messages should not be used")


@dataclass(frozen=True)
class _EditReplayOperation:
    name: Literal["edit"] = "edit"

    async def prepare(
        self,
        session: AsyncSession,
        *,
        checkpoint_history: _FakeCheckpointHistory,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        service = ChatRunService(session, _service_request(checkpoint_history))
        return await service.prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_message_id,
            payload=payload,
        )


@dataclass(frozen=True)
class _RerunReplayOperation:
    name: Literal["rerun"] = "rerun"

    async def prepare(
        self,
        session: AsyncSession,
        *,
        checkpoint_history: _FakeCheckpointHistory,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        service = ChatRunService(session, _service_request(checkpoint_history))
        return await service.prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_message_id,
            payload=payload,
        )


_ReplayOperation = _EditReplayOperation | _RerunReplayOperation

_REPLAY_OPERATIONS = (
    _EditReplayOperation(),
    _RerunReplayOperation(),
)


def _selection() -> dict:
    return {
        "document_id": str(uuid4()),
        "text": "selected text",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }


def _expected_selection(selection: dict) -> dict:
    return {
        "document_id": selection["document_id"],
        "text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
            }
        ],
    }
