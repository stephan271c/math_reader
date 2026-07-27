"""Typed plans for replacing chat messages after replay streaming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias
from uuid import UUID

from app.chat.context.generated_types import PersistableGeneratedContextMessageDraft
from app.chat.context.turn_context_snapshot import TurnContextSnapshotV1
from app.chat.runs.message_metadata import ResolvedEditSelections
from app.chat.repository import ChatRepository
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository


@dataclass(frozen=True, slots=True)
class ChatMessageUpdatePlan:
    """Content plus the single immutable selection owner for an Edit."""

    content: str
    resolved_selections: ResolvedEditSelections
    turn_context: TurnContextSnapshotV1


@dataclass(frozen=True, slots=True)
class AnsweredRegenerationReplacementPlan:
    """Settlement guard for atomically replacing one canonical assistant."""

    human_message_id: UUID
    turn_id: UUID
    expected_assistant_message_id: UUID


@dataclass(frozen=True, slots=True)
class UnansweredRegenerationReplacementPlan:
    """Settlement guard for appending the first canonical assistant."""

    human_message_id: UUID
    turn_id: UUID


@dataclass(frozen=True, slots=True)
class EditReplacementPlan:
    """Settlement facts for changing the latest eligible human message."""

    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...]
    human_message_update: ChatMessageUpdatePlan
    generated_context_drafts: tuple[PersistableGeneratedContextMessageDraft, ...] = ()


RegenerationReplacementPlan: TypeAlias = (
    AnsweredRegenerationReplacementPlan | UnansweredRegenerationReplacementPlan
)
ChatReplacementPlan: TypeAlias = RegenerationReplacementPlan | EditReplacementPlan


async def apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    """Apply a trusted replacement plan inside the assistant transaction."""

    if replacement_plan is None:
        return

    if isinstance(replacement_plan, EditReplacementPlan):
        loaded_messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(
                replacement_plan.human_message_id,
                *replacement_plan.delete_message_ids,
            ),
        )
        message = loaded_messages[0]
        delete_messages = loaded_messages[1:]
        thread = await repository.reload_thread_for_metadata_mutation(thread_id)
        anchor_service = DocumentChatAnchorService(
            DocumentsRepository(repository.session),
            DocumentChatAnchorRepository(repository.session),
        )
        resolved_selections = replacement_plan.human_message_update.resolved_selections
        existing_anchors = (
            await anchor_service.load_submitted_selection_anchors(
                human_message=message,
            )
            if resolved_selections.selection_was_explicit
            else ()
        )

        await repository.delete_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=replacement_plan.human_message_id,
        )
        repository.stage_context_replacement_document_ledger(
            thread=thread,
            generated_context_drafts=replacement_plan.generated_context_drafts,
        )
        repository.stage_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=replacement_plan.human_message_id,
            turn_id=replacement_plan.turn_id,
            generated_context_drafts=replacement_plan.generated_context_drafts,
        )
        message = await repository.update_human_message_for_edit(
            message,
            content=replacement_plan.human_message_update.content,
            selections=resolved_selections.selections,
            turn_context=replacement_plan.human_message_update.turn_context,
            turn_id=replacement_plan.turn_id,
        )
        if resolved_selections.selection_was_explicit:
            anchor_service.stage_submitted_selection_anchor_reconciliation(
                human_message=message,
                selections=resolved_selections.selections,
                existing=existing_anchors,
            )
    elif isinstance(replacement_plan, AnsweredRegenerationReplacementPlan):
        delete_messages = await repository.list_messages_by_ids(
            thread_id=thread_id,
            message_ids=(replacement_plan.expected_assistant_message_id,),
        )
    elif isinstance(replacement_plan, UnansweredRegenerationReplacementPlan):
        delete_messages = []
    else:
        raise TypeError("Unsupported chat replacement plan.")

    if delete_messages:
        await repository.delete_messages(delete_messages)
