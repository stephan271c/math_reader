"""Convert persisted generated-context rows back into rerunnable drafts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_types import GeneratedContextMessageDraft

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


def draft_from_persisted_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    return GeneratedContextMessageDraft(
        event=record.event,
        content=message.content,
        metadata_json=record.metadata_json,
    )
