"""Persistence boundary for completed assistant stream responses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from uuid import UUID

from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import (
    AssistantCitationContext,
    AssistantMessageMetadata,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantUiPart,
    assistant_message_metadata,
)
from app.chat.context.message_metadata_types import StreamMessageMetadata
from app.chat.context.types import PreparedPdfChatContext
from app.chat.context.snapshot import ChatContextSnapshot
from app.chat.runs.replacement import (
    ChatReplacementPlan,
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
    persisted_ui_parts: Sequence[AssistantUiPart],
    activity_duration_ms: int | None = None,
    citation_context: AssistantCitationContext | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
    canonical_checkpoint: CanonicalCheckpointRef,
    input_checkpoint_id: str | None = None,
    context_snapshot_builder: Callable[[int], ChatContextSnapshot | None] | None = None,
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
        if input_checkpoint_id is not None:
            await repository.set_human_input_checkpoint(
                thread_id=thread_id,
                human_message_id=human_message_id,
                turn_id=turn_id,
                checkpoint_id=input_checkpoint_id,
            )
        finalized_ui_parts = tuple(persisted_ui_parts)
        if (
            "".join(
                part.text
                for part in finalized_ui_parts
                if isinstance(part, AssistantTextPart)
            )
            != emitted_text
        ):
            raise ValueError(
                "Assistant emitted text contradicts its ordered display parts."
            )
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
                part_id=f"part-{assistant_message_id}-{len(finalized_ui_parts)}",
            )
        canonical_revision = await repository.advance_canonical_revision(thread_id)
        context_snapshot = (
            None
            if context_snapshot_builder is None
            else context_snapshot_builder(canonical_revision)
        )
        await repository.create_assistant_message(
            thread_id=thread_id,
            message_id=assistant_message_id,
            metadata_json=_assistant_metadata(
                persisted_ui_parts=finalized_ui_parts,
                citation_context=citation_context,
                canonical_checkpoint=canonical_checkpoint,
                activity_duration_ms=activity_duration_ms,
                context_snapshot=context_snapshot,
            ),
            turn_id=turn_id,
        )
        await repository.touch_thread(thread_id)
        await session.commit()
        return annotation_part


def _assistant_metadata(
    *,
    persisted_ui_parts: Sequence[AssistantUiPart],
    citation_context: AssistantCitationContext | None = None,
    canonical_checkpoint: CanonicalCheckpointRef,
    activity_duration_ms: int | None = None,
    context_snapshot: ChatContextSnapshot | None = None,
) -> AssistantMessageMetadata:
    """Build canonical metadata before the repository detaches it for the ORM."""

    return assistant_message_metadata(
        ui_parts=persisted_ui_parts,
        citation_context=citation_context,
        checkpoint_id=canonical_checkpoint.checkpoint_id,
        activity_duration_ms=activity_duration_ms,
        context_snapshot=context_snapshot,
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
