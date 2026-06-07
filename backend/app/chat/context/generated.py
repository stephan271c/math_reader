from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.reading_position import (
    render_reading_position_context as _render_reading_position_context,
)
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
    draft_from_persisted_generated_context,
)
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.selection_types import SelectionInput
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


def build_turn_generated_context(
    *,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    include_reading_position: bool = False,
    project_documents_added: Sequence[ProjectDocumentContextEvent] = (),
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = (),
    mentioned_statements: Sequence[MentionedStatementContext] = (),
) -> tuple[GeneratedContextMessageDraft, ...]:
    return build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selection=selection,
            current_pdf=current_pdf,
            include_reading_position=include_reading_position,
            project_documents_added=project_documents_added,
            project_documents_changed=project_documents_changed,
            mentioned_statements=mentioned_statements,
        )
    )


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
