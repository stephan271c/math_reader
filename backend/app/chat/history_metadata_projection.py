"""Project stored chat metadata, including read-only legacy enrichment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantUiPartV2,
    assistant_metadata_from_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.public_metadata import (
    CurrentChatMessageMetadataInvalidError,
    PublicChatMessageMetadata,
    project_public_assistant_metadata,
    project_public_chat_message_metadata,
)
from app.chat.statement_mention_annotations import (
    build_statement_mention_annotations_part_from_registry,
)
from app.statement_index.mentions import (
    statement_name_registry_from_document_records,
)
from app.statement_index.repository import StatementIndexRepository


@dataclass(frozen=True, slots=True)
class _LegacyAssistantProjection:
    """One history-only assistant value waiting on a shared document registry."""

    position: int
    metadata: AssistantMessageMetadata
    ui_parts: tuple[AssistantUiPartV2, ...]


async def project_chat_history_metadata(
    *,
    session: AsyncSession,
    messages: Sequence[ChatMessage],
) -> tuple[PublicChatMessageMetadata | None, ...]:
    """Project history, resolving legacy assistants once per referenced document."""

    projected: list[PublicChatMessageMetadata | None] = [None] * len(messages)
    pending_by_document: dict[UUID, list[_LegacyAssistantProjection]] = {}

    for position, message in enumerate(messages):
        if message.role != ChatMessageRole.ai or message.metadata_json is None:
            projected[position] = project_public_chat_message_metadata(
                message_id=message.id,
                role=message.role,
                metadata=message.metadata_json,
            )
            continue

        canonical = _hydrate_assistant_metadata(message)
        if _has_statement_mention_annotations(canonical.ui_parts):
            projected[position] = project_public_assistant_metadata(canonical)
            continue
        citation_context = canonical.citation_context
        document_id = (
            citation_context.current_pdf_document_id
            if citation_context is not None
            else None
        )
        if document_id is None:
            projected[position] = project_public_assistant_metadata(canonical)
            continue

        ui_parts = canonical.ui_parts
        if message.content and not any(
            isinstance(part, AssistantTextPart) for part in ui_parts
        ):
            ui_parts = (
                *ui_parts,
                AssistantTextPart(type="text", text=message.content, state="done"),
            )
        pending_by_document.setdefault(UUID(document_id), []).append(
            _LegacyAssistantProjection(
                position=position,
                metadata=canonical,
                ui_parts=ui_parts,
            )
        )

    repository = StatementIndexRepository(session)
    for document_id, pending in pending_by_document.items():
        records = await repository.list_document_statement_records(
            document_id=document_id
        )
        registry = statement_name_registry_from_document_records(records)
        for item in pending:
            annotation_part = build_statement_mention_annotations_part_from_registry(
                ui_parts=item.ui_parts,
                registry=registry,
            )
            projected[item.position] = project_public_assistant_metadata(
                item.metadata,
                ui_parts_override=(*item.ui_parts, annotation_part),
            )

    return tuple(projected)


def _hydrate_assistant_metadata(message: ChatMessage) -> AssistantMessageMetadata:
    try:
        return assistant_metadata_from_storage(
            message.metadata_json,
            message_id=message.id,
        )
    except ValueError as exc:
        raise CurrentChatMessageMetadataInvalidError(str(exc)) from exc


def _has_statement_mention_annotations(
    ui_parts: Sequence[AssistantUiPartV2],
) -> bool:
    return any(
        isinstance(part, AssistantStatementMentionAnnotationsPart) for part in ui_parts
    )
