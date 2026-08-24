from __future__ import annotations

from uuid import uuid4

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionPage,
    ChatSelectionRect,
)
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextSnapshotV1,
    build_turn_context_messages,
)
from app.chat.schemas import (
    ChatAssistantHistoryMessageRead,
    ChatHumanHistoryMessageRead,
)


def test_current_turn_context_renders_compact_selection_without_snapshot_storage() -> (
    None
):
    document_id = uuid4()
    inputs = TurnContextBuildInputs(
        selections=(
            ChatSelection(
                document_id=document_id,
                document_title="Selected.pdf",
                pages=(
                    ChatSelectionPage(
                        page_index=1,
                        rects=(ChatSelectionRect(x0=1, y0=2, x1=3, y1=4),),
                    ),
                ),
                text="selected text",
            ),
        ),
        current_pdf=CurrentPdfContext(),
    )

    [message] = build_turn_context_messages(inputs)

    assert str(document_id) in message.content
    assert "Selected.pdf" in message.content
    assert "selected text" in message.content
    for schema in (ChatHumanHistoryMessageRead, ChatAssistantHistoryMessageRead):
        assert "turn_context_json" not in schema.model_json_schema()["properties"]


def test_historical_v1_validator_remains_only_for_immutable_migration() -> None:
    TurnContextSnapshotV1.from_metadata(
        {
            "version": 1,
            "frozen_model_context": "historical bytes",
            "selections": [
                {
                    "document_id": str(uuid4()),
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                    "text": "legacy selected text",
                    "raw_pdf_text": "validated then discarded",
                }
            ],
            "project_documents_added": [],
            "project_documents_changed": [],
            "mentioned_statements": None,
            "emitted_reading_position": None,
            "last_announced_reading_position": None,
        }
    )
