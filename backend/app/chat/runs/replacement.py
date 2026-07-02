"""Immutable plans for replacing chat tail messages after replay streaming."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import UUID

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository


@dataclass(frozen=True, slots=True, init=False)
class ChatMessageUpdatePlan:
    """Frozen edit payload for the human message being replayed."""

    message_id: UUID
    content: str
    turn_id: UUID
    _metadata_json: ChatMessageMetadata | None = field(repr=False, compare=True)

    def __init__(
        self,
        message_id: UUID,
        content: str,
        metadata_json: ChatMessageMetadata | None,
        turn_id: UUID,
    ) -> None:
        object.__setattr__(self, "message_id", message_id)
        object.__setattr__(self, "content", content)
        object.__setattr__(
            self, "_metadata_json", _copy_chat_message_metadata(metadata_json)
        )
        object.__setattr__(self, "turn_id", turn_id)

    @property
    def metadata_json(self) -> ChatMessageMetadata | None:
        """Return a defensive copy so callers cannot mutate the plan."""

        return _copy_chat_message_metadata(self._metadata_json)


@dataclass(frozen=True, slots=True)
class _GeneratedContextDraftSnapshot:
    """Frozen copy of generated-context draft data held until replacement."""

    event: ContextEvent
    content: str
    _metadata_json: GeneratedContextMetadata = field(repr=False, compare=True)

    @classmethod
    def from_draft(
        cls,
        draft: GeneratedContextMessageDraft,
    ) -> _GeneratedContextDraftSnapshot:
        return cls(
            event=draft.event,
            content=draft.content,
            _metadata_json=_copy_generated_context_metadata(draft.metadata_json),
        )

    def to_draft_projection(self) -> GeneratedContextMessageDraft:
        return GeneratedContextMessageDraft(
            event=self.event,
            content=self.content,
            metadata_json=_copy_generated_context_metadata(self._metadata_json),
        )


@dataclass(frozen=True, slots=True, init=False)
class ChatReplacementPlan:
    """Validated rerun/edit replacement contract for a visible message tail.

    ``expected_tail_message_ids`` is the optimistic concurrency guard: the plan
    is applied only if the visible thread tail still matches what was prepared.
    """

    expected_tail_message_ids: tuple[UUID, ...]
    human_message_id: UUID
    turn_id: UUID
    delete_message_ids: tuple[UUID, ...] = ()
    update_human_message: ChatMessageUpdatePlan | None = None
    _generated_context_draft_snapshots: tuple[_GeneratedContextDraftSnapshot, ...] = (
        field(default=(), init=False, repr=False, compare=True)
    )

    def __init__(
        self,
        *,
        expected_tail_message_ids: Sequence[UUID],
        human_message_id: UUID,
        turn_id: UUID,
        delete_message_ids: Sequence[UUID] = (),
        update_human_message: ChatMessageUpdatePlan | None = None,
        generated_context_drafts: Sequence[GeneratedContextMessageDraft] = (),
    ) -> None:
        generated_context_snapshots = tuple(
            _GeneratedContextDraftSnapshot.from_draft(draft)
            for draft in generated_context_drafts
        )
        object.__setattr__(
            self,
            "expected_tail_message_ids",
            tuple(expected_tail_message_ids),
        )
        object.__setattr__(
            self,
            "human_message_id",
            human_message_id,
        )
        object.__setattr__(
            self,
            "turn_id",
            turn_id,
        )
        object.__setattr__(
            self,
            "delete_message_ids",
            tuple(delete_message_ids),
        )
        object.__setattr__(
            self,
            "update_human_message",
            update_human_message,
        )
        object.__setattr__(
            self,
            "_generated_context_draft_snapshots",
            generated_context_snapshots,
        )
        if self.update_human_message is None:
            self._validate_rerun()
        else:
            self._validate_edit()

    @classmethod
    def for_rerun(
        cls,
        *,
        assistant_message_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = (),
    ) -> ChatReplacementPlan:
        return cls(
            expected_tail_message_ids=(assistant_message_id,),
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=(assistant_message_id,),
            generated_context_drafts=generated_context_drafts,
        )

    @classmethod
    def for_edit(
        cls,
        *,
        human_message_id: UUID,
        turn_id: UUID,
        delete_message_ids: tuple[UUID, ...],
        update_human_message: ChatMessageUpdatePlan,
        generated_context_drafts: tuple[GeneratedContextMessageDraft, ...] = (),
    ) -> ChatReplacementPlan:
        return cls(
            expected_tail_message_ids=(human_message_id, *delete_message_ids),
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=delete_message_ids,
            update_human_message=update_human_message,
            generated_context_drafts=generated_context_drafts,
        )

    def generated_context_draft_projections(
        self,
    ) -> tuple[GeneratedContextMessageDraft, ...]:
        return tuple(
            snapshot.to_draft_projection()
            for snapshot in self._generated_context_draft_snapshots
        )

    @property
    def generated_context_drafts(self) -> tuple[GeneratedContextMessageDraft, ...]:
        return self.generated_context_draft_projections()

    def _validate_rerun(self) -> None:
        if len(self.expected_tail_message_ids) != 1:
            raise ValueError(
                "Rerun replacement requires exactly one expected assistant message."
            )
        if self.delete_message_ids != self.expected_tail_message_ids:
            raise ValueError(
                "Rerun replacement delete ids must match the expected assistant message."
            )
        assistant_message_id = self.expected_tail_message_ids[0]
        if assistant_message_id == self.human_message_id:
            raise ValueError(
                "Rerun replacement assistant message id must differ from the human "
                "message id."
            )

    def _validate_edit(self) -> None:
        update_plan = self.update_human_message
        if update_plan is None:
            raise ValueError("Edit replacement requires a human message update plan.")
        if not self.expected_tail_message_ids:
            raise ValueError("Edit replacement expected tail cannot be empty.")
        if self.expected_tail_message_ids[0] != self.human_message_id:
            raise ValueError(
                "Edit replacement expected tail must start with the human message id."
            )
        if self.delete_message_ids != self.expected_tail_message_ids[1:]:
            raise ValueError(
                "Edit replacement delete ids must match the expected tail suffix."
            )
        if self.human_message_id in self.delete_message_ids:
            raise ValueError(
                "Edit replacement delete ids must not include the human message id."
            )
        self._ensure_unique_message_ids(
            "Edit replacement expected tail",
            self.expected_tail_message_ids,
        )
        self._ensure_unique_message_ids(
            "Edit replacement delete ids",
            self.delete_message_ids,
        )
        if update_plan.message_id != self.human_message_id:
            raise ValueError(
                "Edit replacement update message id must match the human message id."
            )
        if update_plan.turn_id != self.turn_id:
            raise ValueError(
                "Edit replacement update turn id must match the replacement turn id."
            )

    @staticmethod
    def _ensure_unique_message_ids(
        field_name: str,
        message_ids: tuple[UUID, ...],
    ) -> None:
        if len(set(message_ids)) != len(message_ids):
            raise ValueError(f"{field_name} must not contain duplicate ids.")


async def apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    """Apply a prepared replacement plan if the visible thread tail is unchanged."""

    if replacement_plan is None:
        return

    actual_tail = await repository.list_visible_tail_message_ids(
        thread_id=thread_id,
        limit=len(replacement_plan.expected_tail_message_ids),
    )
    _ensure_replacement_tail(
        actual_tail=actual_tail,
        replacement_plan=replacement_plan,
    )
    if replacement_plan.update_human_message is None:
        await _ensure_rerun_human_message_turn(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )

    await repository.replace_context_messages_for_human(
        thread_id=thread_id,
        human_message_id=replacement_plan.human_message_id,
        turn_id=replacement_plan.turn_id,
        generated_context_drafts=replacement_plan.generated_context_draft_projections(),
    )

    if replacement_plan.update_human_message is not None:
        update_plan = replacement_plan.update_human_message
        message = await repository.get_message(
            thread_id=thread_id,
            message_id=update_plan.message_id,
        )
        if message is None:
            raise RuntimeError(
                f"Cannot apply chat edit; message {update_plan.message_id} not found."
            )
        await repository.update_message(
            message,
            content=update_plan.content,
            metadata_json=update_plan.metadata_json,
            turn_id=update_plan.turn_id,
        )

    delete_messages = await repository.list_messages_by_ids(
        thread_id=thread_id,
        message_ids=replacement_plan.delete_message_ids,
    )
    if delete_messages:
        await repository.delete_messages(delete_messages)


async def _ensure_rerun_human_message_turn(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan,
) -> None:
    """Ensure rerun context is still tied to the original human turn."""

    human_message = await repository.get_message_by_role(
        thread_id=thread_id,
        message_id=replacement_plan.human_message_id,
        role=ChatMessageRole.human,
    )
    if human_message is None:
        raise RuntimeError(
            "Cannot apply chat replacement; human message "
            f"{replacement_plan.human_message_id} not found."
        )
    if human_message.turn_id != replacement_plan.turn_id:
        raise RuntimeError(
            "Cannot apply chat replacement; human message "
            f"{replacement_plan.human_message_id} has turn id "
            f"{human_message.turn_id}, expected {replacement_plan.turn_id}."
        )


def _ensure_replacement_tail(
    *,
    actual_tail: tuple[UUID, ...],
    replacement_plan: ChatReplacementPlan,
) -> None:
    """Reject replacement if another visible message appeared during streaming."""

    expected = replacement_plan.expected_tail_message_ids
    if actual_tail != expected:
        raise RuntimeError(
            "Cannot apply chat replacement; thread messages changed while the "
            "replacement response was streaming."
        )


def _copy_chat_message_metadata(
    metadata_json: ChatMessageMetadata | None,
) -> ChatMessageMetadata | None:
    if metadata_json is None:
        return None
    return deepcopy(metadata_json)


def _copy_generated_context_metadata(
    metadata_json: GeneratedContextMetadata,
) -> GeneratedContextMetadata:
    return deepcopy(metadata_json)
