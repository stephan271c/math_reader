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
    build_turn_context_messages,
)


def test_current_turn_context_renders_compact_selection() -> None:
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
