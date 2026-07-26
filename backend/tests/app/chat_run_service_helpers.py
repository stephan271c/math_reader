from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid4

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from doc_processing.layout.alignment_policy import (
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
)
from doc_processing.layout.pdf_line_index import PDF_LINE_INDEX_VERSION
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
)


class _FakeCheckpointHistory:
    def __init__(
        self,
        *,
        before_human_checkpoint_id: str | None = "cp-before-human",
    ) -> None:
        self.before_human_checkpoint_id = before_human_checkpoint_id
        self.before_human_checkpoint_ref = (
            None
            if before_human_checkpoint_id is None
            else CanonicalCheckpointRef(
                checkpoint_id=before_human_checkpoint_id,
                turn_id=uuid4(),
                producer_assistant_run_id=uuid4(),
            )
        )
        self.before_turn_calls: list[tuple[UUID, UUID]] = []
        self.resolved_head_ref: CanonicalCheckpointRef | None = None

    async def checkpoint_before_turn(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        canonical_assistant: ChatMessage,
    ) -> CanonicalCheckpointRef | None:
        del canonical_assistant
        self.before_turn_calls.append((thread_id, turn_id))
        return self.before_human_checkpoint_ref

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        del thread_id
        turn_id = assistant_message.turn_id
        assert turn_id is not None
        self.resolved_head_ref = CanonicalCheckpointRef(
            checkpoint_id=self.before_human_checkpoint_id or "cp-after-assistant",
            turn_id=UUID(str(turn_id)),
            producer_assistant_run_id=UUID(str(assistant_message.id)),
        )
        return self.resolved_head_ref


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
        "alignment_policy_id": ALIGNMENT_POLICY_ID,
        "alignment_policy_provenance_version": ALIGNMENT_POLICY_PROVENANCE_VERSION,
        "alignment_policy_implementation_version": ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
        "normalization_profile_id": ALIGNMENT_NORMALIZATION_PROFILE_ID,
        "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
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


def _selection(document_id: UUID | None = None) -> dict:
    return {
        "document_id": str(document_id or uuid4()),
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
