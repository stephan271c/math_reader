"""Persistence boundary for completed assistant stream responses."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import (
    AssistantCitationContext,
    AssistantMessageMetadataV2,
    AssistantStatementMentionAnnotationsPart,
    AssistantUiPartV2,
    assistant_metadata_v2,
)
from app.chat.context.message_metadata_types import StreamMessageMetadata
from app.chat.context.types import PreparedPdfChatContext
from app.chat.runs.replacement import (
    ChatReplacementPlan,
    EditReplacementPlan,
    apply_replacement_plan,
)
from app.chat.repository import ChatRepository
from app.chat.statement_mention_annotations import append_statement_mention_annotations
from app.db.session import get_session_factory

__all__ = [
    "citation_context_from_chat_context",
    "persist_assistant_message",
    "stream_message_metadata",
]


async def persist_assistant_message(
    *,
    thread_id: UUID,
    human_message_id: UUID,
    assistant_message_id: UUID,
    turn_id: UUID,
    emitted_text: str,
    persisted_ui_parts: Sequence[AssistantUiPartV2],
    citation_context: AssistantCitationContext | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
    canonical_checkpoint: CanonicalCheckpointRef,
) -> AssistantStatementMentionAnnotationsPart | None:
    """Persist the assembled assistant text and replayable UI parts atomically."""

    canonical_checkpoint.validate()
    if canonical_checkpoint.turn_id != turn_id:
        raise ValueError("Canonical checkpoint turn does not match the assistant turn.")
    if canonical_checkpoint.producer_assistant_run_id != assistant_message_id:
        raise ValueError(
            "Canonical checkpoint producer does not match the assistant run."
        )
    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )
        finalized_ui_parts = tuple(persisted_ui_parts)
        annotation_part: AssistantStatementMentionAnnotationsPart | None = None
        if (
            citation_context is not None
            and citation_context.current_pdf_document_id is not None
        ):
            (
                finalized_ui_parts,
                annotation_part,
            ) = await append_statement_mention_annotations(
                session=session,
                document_id=UUID(citation_context.current_pdf_document_id),
                ui_parts=finalized_ui_parts,
            )
        await repository.create_assistant_message(
            thread_id=thread_id,
            content=emitted_text,
            message_id=assistant_message_id,
            metadata_json=_assistant_metadata(
                emitted_text=emitted_text,
                persisted_ui_parts=finalized_ui_parts,
                citation_context=citation_context,
                canonical_checkpoint=canonical_checkpoint,
            ),
            turn_id=turn_id,
        )
        await repository.advance_canonical_revision(
            thread_id,
            prefix_last_message_id=(
                replacement_plan.prefix_last_message_id
                if isinstance(replacement_plan, EditReplacementPlan)
                else human_message_id
            ),
        )
        await repository.touch_thread(thread_id)
        await session.commit()
        return annotation_part


def _assistant_metadata(
    *,
    emitted_text: str,
    persisted_ui_parts: Sequence[AssistantUiPartV2],
    citation_context: AssistantCitationContext | None = None,
    canonical_checkpoint: CanonicalCheckpointRef,
) -> AssistantMessageMetadataV2:
    """Build canonical metadata before the repository detaches it for the ORM."""

    return assistant_metadata_v2(
        ui_parts=persisted_ui_parts,
        citation_context=citation_context,
        empty_response=not emitted_text,
        canonical_checkpoint=canonical_checkpoint,
    )


def citation_context_from_chat_context(
    context: PreparedPdfChatContext,
) -> AssistantCitationContext | None:
    """Capture the active PDF context as stable message metadata."""

    document_id = context.current_pdf.document_id
    if document_id is None:
        return None
    return AssistantCitationContext(current_pdf_document_id=document_id)


def stream_message_metadata(
    *,
    citation_context: AssistantCitationContext | None,
) -> StreamMessageMetadata | None:
    """Build optional presentation metadata for the live assistant message."""

    if citation_context is None:
        return None
    return {
        "citation_context": {
            "current_pdf_document_id": citation_context.current_pdf_document_id
        }
    }
