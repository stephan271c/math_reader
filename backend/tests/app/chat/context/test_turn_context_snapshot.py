from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.selection_types import (
    chat_selection_from_storage_v1,
)
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
    snapshot_from_turn_context,
)
from app.chat.schemas import ChatMessageRead
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot


def _reading_inputs() -> TurnContextBuildInputs:
    return TurnContextBuildInputs(
        selections=(),
        current_pdf=CurrentPdfContext.from_metadata(
            {
                "name": "Paper.pdf",
                "document_id": str(uuid4()),
                "page": {"page_index": 3, "markdown_window": None},
            },
            context="test reading position",
        ),
        include_reading_position=True,
    )


def test_turn_context_full_and_empty_round_trip_preserves_every_field() -> None:
    inputs = _reading_inputs()
    selection = chat_selection_from_storage_v1(
        {
            "document_id": str(uuid4()),
            "document_title": "Selected.pdf",
            "pages": [
                {
                    "page_index": 1,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "text": "selected text",
        }
    )
    added = ProjectDocumentContextEvent(
        snapshot=ProjectDocumentSnapshot(
            id=str(uuid4()),
            title="Added.pdf",
            status="uploaded",
            checksum_sha256="added-checksum",
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
        model_status="no_ocr_markdown",
    )
    changed = ProjectDocumentContextEvent(
        snapshot=ProjectDocumentSnapshot(
            id=str(uuid4()),
            title="Changed.pdf",
            status="indexed",
            checksum_sha256="changed-checksum",
            source_pdf_sha256="source",
            ocr_markdown_sha256="markdown",
            ocr_blocks_sha256="blocks",
        ),
        model_status="fully_indexed",
    )
    mentioned = MentionedStatementsContext(
        document_id=str(uuid4()),
        document_title="Mentioned.pdf",
        mentioned_statements=(
            MentionedStatementSnapshot(
                statement_index=4,
                name="Theorem 4",
                reference_names=("Lemma 2",),
                used_by_names=("Corollary 5",),
                markdown_start_line=10,
                markdown_end_line=12,
                proof_markdown_start_line=14,
                proof_markdown_end_line=18,
            ),
        ),
    )
    full = TurnContextSnapshotV1(
        frozen_model_context="historical bytes",
        selections=(selection,),
        project_documents_added=(added,),
        project_documents_changed=(changed,),
        mentioned_statements=mentioned,
        emitted_reading_position=inputs.current_pdf,
        last_announced_reading_position=inputs.current_pdf,
    )
    empty = snapshot_from_turn_context(
        inputs=TurnContextBuildInputs(
            selections=(),
            current_pdf=inputs.current_pdf,
        ),
        messages=(),
        prior_last_announced_reading_position=full.last_announced_reading_position,
    )

    metadata = full.to_metadata()
    assert TurnContextSnapshotV1.from_metadata(metadata) == full
    assert [item["text"] for item in metadata["selections"]] == ["selected text"]
    assert [
        event["snapshot"]["title"] for event in metadata["project_documents_added"]
    ] == ["Added.pdf"]
    assert [
        event["snapshot"]["title"] for event in metadata["project_documents_changed"]
    ] == ["Changed.pdf"]
    assert TurnContextSnapshotV1.from_metadata(empty.to_metadata()) == empty
    assert empty.frozen_model_context == ""
    assert empty.emitted_reading_position is None
    assert empty.last_announced_reading_position == full.emitted_reading_position

    malformed_unrelated = {
        "version": 1,
        "frozen_model_context": "frozen",
        "selections": "malformed but unrelated",
    }
    with pytest.raises(TurnContextSnapshotDecodeError, match="exact V1 fields"):
        TurnContextSnapshotV1.from_metadata(malformed_unrelated)
    assert "turn_context_json" not in ChatMessageRead.model_json_schema()["properties"]
