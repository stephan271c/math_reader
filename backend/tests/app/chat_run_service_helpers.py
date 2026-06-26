from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid4

from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
)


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


def _page_alignment_json(
    *,
    document_id: UUID,
    page_index: int,
    source_hashes: Mapping[str, str | None],
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": ALIGNMENT_SHARD_VERSION,
        "source_alignment_version": ALIGNMENT_VERSION,
        "document_id": str(document_id),
        "page_index": page_index,
        "page": {"page_index": page_index, "width": 360.0, "height": 400.0},
        "source_hashes": dict(source_hashes),
        "lines": lines,
        "build_summary": {
            "line_count": len(lines),
            "mapped_line_count": sum(
                1 for line in lines if line.get("markdown_fragments")
            ),
        },
    }


async def _fail_list_messages(
    self: ChatRepository, thread_id: UUID
) -> list[ChatMessage]:
    del self, thread_id
    raise AssertionError("list_messages should not be used")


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
