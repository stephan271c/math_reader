from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from app.chat.context_types import CurrentPdfPageContext
from app.chat.context_rendering import (
    render_active_selection_context,
    render_mentioned_statements_context,
    render_project_documents_added_context,
    render_project_documents_changed_context,
    render_reading_position_context as render_page_reading_position_context,
)
from app.chat.generated_context_records import (
    CONTEXT_EVENT_ORDER,
    ContextEvent,
    GeneratedContextRecord,
)
from app.chat.message_metadata_types import ChatMessageMetadata
from app.chat.project_document_context_types import ProjectDocumentContextEvent
from app.chat.selection_types import SelectionInput
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class CurrentPdfContext:
    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None


@dataclass(frozen=True, slots=True)
class GeneratedContextMessageDraft:
    event: ContextEvent
    content: str
    metadata_json: ChatMessageMetadata


def build_turn_generated_context(
    *,
    selection: SelectionInput | None,
    current_pdf: CurrentPdfContext,
    include_reading_position: bool = False,
    project_documents_added: Sequence[ProjectDocumentContextEvent] = (),
    project_documents_changed: Sequence[ProjectDocumentContextEvent] = (),
    mentioned_statements: Sequence[MentionedStatementContext] = (),
) -> tuple[GeneratedContextMessageDraft, ...]:
    drafts: list[GeneratedContextMessageDraft] = []
    if project_documents_added:
        added_items = [
            event_payload["item"] for event_payload in project_documents_added
        ]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_added",
                content=render_project_documents_added_context(added_items),
                metadata_json=_generated_context_metadata(
                    extra={
                        "project_documents": added_items,
                        "project_document_snapshots": [
                            event_payload["snapshot"]
                            for event_payload in project_documents_added
                        ],
                    },
                ),
            )
        )
    if project_documents_changed:
        changed_items = [
            event_payload["item"] for event_payload in project_documents_changed
        ]
        drafts.append(
            GeneratedContextMessageDraft(
                event="project_document_changed",
                content=render_project_documents_changed_context(changed_items),
                metadata_json=_generated_context_metadata(
                    extra={
                        "project_documents": changed_items,
                        "project_document_snapshots": [
                            event_payload["snapshot"]
                            for event_payload in project_documents_changed
                        ],
                    },
                ),
            )
        )
    if include_reading_position:
        reading_position = render_reading_position_context(current_pdf)
        if reading_position is not None:
            drafts.append(
                GeneratedContextMessageDraft(
                    event="reading_position",
                    content=reading_position,
                    metadata_json=_generated_context_metadata(
                        extra={
                            "reading_position": {
                                "current_pdf_name": current_pdf.name,
                                "document_id": current_pdf.document_id,
                            },
                            "current_pdf_page": current_pdf.page,
                        },
                    ),
                )
            )
    if selection is not None:
        drafts.append(
            GeneratedContextMessageDraft(
                event="active_selection",
                content=render_active_selection_context(selection),
                metadata_json=_generated_context_metadata(
                    extra={"selection": selection},
                ),
            )
        )
    if mentioned_statements:
        statements = list(mentioned_statements)
        drafts.append(
            GeneratedContextMessageDraft(
                event="mentioned_statements",
                content=render_mentioned_statements_context(statements),
                metadata_json=_generated_context_metadata(
                    extra={"mentioned_statements": statements},
                ),
            )
        )
    drafts.sort(key=lambda draft: CONTEXT_EVENT_ORDER.get(draft.event, 100))
    return tuple(drafts)


def render_reading_position_context(
    current_pdf: CurrentPdfContext,
) -> str | None:
    return render_page_reading_position_context(
        current_pdf_name=current_pdf.name,
        current_pdf_document_id=current_pdf.document_id,
        page=current_pdf.page,
    )


def draft_from_persisted_context_message(
    message: "ChatMessage",
) -> GeneratedContextMessageDraft | None:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return None
    event = record.event
    if event not in CONTEXT_EVENT_ORDER:
        return None
    return GeneratedContextMessageDraft(
        event=cast(ContextEvent, event),
        content=message.content,
        metadata_json=record.to_message_metadata(),
    )


def _generated_context_metadata(
    *,
    extra: dict[str, Any] | None = None,
) -> ChatMessageMetadata:
    metadata: dict[str, Any] = {}
    if extra:
        metadata.update(extra)
    return cast(ChatMessageMetadata, metadata)
