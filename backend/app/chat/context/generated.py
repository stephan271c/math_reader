from __future__ import annotations

from typing import TYPE_CHECKING

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.reading_position import (
    render_reading_position_context as _render_reading_position_context,
)
from app.chat.context.events.registry import (
    draft_from_persisted_generated_context,
)
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_types import GeneratedContextMessageDraft

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return _render_reading_position_context(current_pdf)


def draft_from_persisted_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    return draft_from_persisted_generated_context(
        event=record.event,
        content=message.content,
        payload=record.payload,
    )
