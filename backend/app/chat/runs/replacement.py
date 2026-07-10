"""Typed plans for replacing chat messages after replay streaming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias
from uuid import UUID

from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.message_metadata import EditSelectionKind, stored_message_selection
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
class RerunReplacementPlan:
    """Settlement facts for regenerating the latest assistant response."""

    human_message_id: UUID
    turn_id: UUID
    assistant_message_id: UUID
    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = ()


@dataclass(frozen=True, slots=True)
class EditReplacementPlan:
    """Settlement facts for changing the latest eligible human message."""

    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...]
    human_message_update: ChatMessageUpdatePlan
    selection_kind: EditSelectionKind
    generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = ()


ChatReplacementPlan: TypeAlias = RerunReplacementPlan | EditReplacementPlan


async def apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    """Apply a trusted replacement plan inside the assistant transaction."""

    if replacement_plan is None:
        return

    await repository.replace_context_messages_for_human(
        thread_id=thread_id,
        human_message_id=replacement_plan.human_message_id,
        turn_id=replacement_plan.turn_id,
        generated_context_drafts=replacement_plan.generated_context_drafts,
    )

    if isinstance(replacement_plan, EditReplacementPlan):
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
        await _sync_edited_human_selection_anchor(
            repository=repository,
            thread_id=thread_id,
            message=message,
            selection_kind=replacement_plan.selection_kind,
        )
        delete_message_ids = replacement_plan.delete_message_ids
    else:
        delete_message_ids = (replacement_plan.assistant_message_id,)

    delete_messages = await repository.list_messages_by_ids(
        thread_id=thread_id,
        message_ids=delete_message_ids,
    )
    if delete_messages:
        await repository.delete_messages(delete_messages)


async def _sync_edited_human_selection_anchor(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    message: ChatMessage,
    selection_kind: EditSelectionKind,
) -> None:
    """Synchronize the edited message's server-owned anchor in this transaction."""

    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise RuntimeError(
            f"Cannot synchronize chat selection; thread {thread_id} not found."
        )
    selection = stored_message_selection(message)
    await DocumentChatAnchorService(
        DocumentsRepository(repository.session),
        DocumentChatAnchorRepository(repository.session),
        ProjectsRepository(repository.session),
    ).sync_for_replaced_message_selection(
        project_id=UUID(str(thread.project_id)),
        thread_id=thread_id,
        human_message_id=UUID(str(message.id)),
        selection=selection,
        selection_kind=selection_kind,
    )
