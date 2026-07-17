"""Typed plans for replacing chat messages after replay streaming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias
from uuid import UUID

from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import (
    EditSelectionCollectionKind,
    stored_message_selections,
)
from app.chat.runs.regeneration import require_regeneration_eligibility
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.projects.repository import ProjectsRepository


@dataclass(frozen=True, slots=True)
class ChatMessageUpdatePlan:
    """Content and metadata for the human message changed by an edit."""

    content: str
    metadata_json: ChatMessageMetadata | None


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
    selection_collection_kind: EditSelectionCollectionKind
    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = ()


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
        await repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=replacement_plan.human_message_id,
            turn_id=replacement_plan.turn_id,
            generated_context_drafts=replacement_plan.generated_context_drafts,
        )
        message = await repository.get_message(
            thread_id=thread_id,
            message_id=replacement_plan.human_message_id,
        )
        if message is None:
            raise RuntimeError(
                "Cannot apply chat edit; message "
                f"{replacement_plan.human_message_id} not found."
            )
        message = await repository.update_message(
            message,
            content=replacement_plan.human_message_update.content,
            metadata_json=replacement_plan.human_message_update.metadata_json,
            turn_id=replacement_plan.turn_id,
        )
        await _replace_edited_human_selection_anchors(
            repository=repository,
            thread_id=thread_id,
            message=message,
            selection_collection_kind=replacement_plan.selection_collection_kind,
        )
        delete_message_ids = replacement_plan.delete_message_ids
    elif isinstance(
        replacement_plan,
        (AnsweredRegenerationReplacementPlan, UnansweredRegenerationReplacementPlan),
    ):
        expected_assistant_message_id = (
            replacement_plan.expected_assistant_message_id
            if isinstance(replacement_plan, AnsweredRegenerationReplacementPlan)
            else None
        )
        eligibility = await require_regeneration_eligibility(
            repository=repository,
            thread_id=thread_id,
            human_message_id=replacement_plan.human_message_id,
            expected_assistant_message_id=expected_assistant_message_id,
        )
        if eligibility.turn_id != replacement_plan.turn_id:
            raise RuntimeError("Regeneration settlement turn is stale.")
        delete_message_ids = (
            ()
            if expected_assistant_message_id is None
            else (expected_assistant_message_id,)
        )
    else:
        raise TypeError("Unsupported chat replacement plan.")

    delete_messages = await repository.list_messages_by_ids(
        thread_id=thread_id,
        message_ids=delete_message_ids,
    )
    if delete_messages:
        await repository.delete_messages(delete_messages)


async def _replace_edited_human_selection_anchors(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    message: ChatMessage,
    selection_collection_kind: EditSelectionCollectionKind,
) -> None:
    """Apply explicit selection edits in the message replacement transaction."""

    if selection_collection_kind is EditSelectionCollectionKind.OMITTED:
        return
    if selection_collection_kind not in (
        EditSelectionCollectionKind.EXPLICIT_EMPTY,
        EditSelectionCollectionKind.EXPLICIT_NONEMPTY,
    ):
        raise ValueError("Unknown edit selection collection kind.")

    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise RuntimeError(
            f"Cannot replace chat selection anchors; thread {thread_id} not found."
        )
    await DocumentChatAnchorService(
        DocumentsRepository(repository.session),
        DocumentChatAnchorRepository(repository.session),
        ProjectsRepository(repository.session),
    ).replace_for_submitted_message_selections(
        project_id=UUID(str(thread.project_id)),
        thread_id=thread_id,
        human_message_id=UUID(str(message.id)),
        selections=stored_message_selections(message),
    )
