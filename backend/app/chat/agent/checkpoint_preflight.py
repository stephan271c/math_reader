"""Audit SQL-retained assistant heads against the configured checkpoint store."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.checkpoints import CanonicalCheckpointError, canonical_ref_from_assistant
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


class RetainedCheckpointStatus(StrEnum):
    """Mutation support classification for one retained assistant row."""

    PRESENT = "present"
    MISSING_REFERENCE = "missing_reference"
    MISSING_CHECKPOINT = "missing_checkpoint"


@dataclass(frozen=True, slots=True)
class RetainedCheckpointAuditEntry:
    thread_id: UUID
    assistant_message_id: UUID
    checkpoint_id: str | None
    status: RetainedCheckpointStatus

    @property
    def supports_checkpoint_mutation(self) -> bool:
        return self.status is RetainedCheckpointStatus.PRESENT


@dataclass(frozen=True, slots=True)
class RetainedCheckpointAuditReport:
    """Deployment-visible result without changing SQL history readability."""

    entries: tuple[RetainedCheckpointAuditEntry, ...]

    @property
    def unsupported(self) -> tuple[RetainedCheckpointAuditEntry, ...]:
        return tuple(
            entry for entry in self.entries if not entry.supports_checkpoint_mutation
        )


class RetainedCheckpointPreflightError(RuntimeError):
    """Raised before serving when retained SQL heads cannot be replayed."""


def require_retained_checkpoint_heads(
    report: RetainedCheckpointAuditReport,
) -> None:
    """Fail the production gate when any retained head is mutation-unsafe."""

    unsupported = report.unsupported
    if not unsupported:
        return
    sample = ", ".join(
        f"assistant {entry.assistant_message_id} ({entry.status.value})"
        for entry in unsupported[:5]
    )
    raise RetainedCheckpointPreflightError(
        f"Retained checkpoint preflight rejected {len(unsupported)} assistant "
        f"head(s): {sample}. SQL history remains readable, but checkpoint-dependent "
        "mutations cannot be admitted."
    )


class _CheckpointHeadResolver(Protocol):
    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> object: ...


async def audit_retained_checkpoint_heads(
    *,
    session: AsyncSession,
    checkpoint_history: _CheckpointHeadResolver,
) -> RetainedCheckpointAuditReport:
    """Classify every retained assistant against an external/configured saver.

    Production startup invokes this against the configured saver for both
    same-database and separate-database layouts. Missing history remains
    projectable from SQL, while the mandatory gate rejects checkpoint-dependent
    traffic before the agent is exposed.
    """

    assistants = tuple(
        (
            await session.scalars(
                select(ChatMessage)
                .where(ChatMessage.role == ChatMessageRole.ai)
                .order_by(
                    ChatMessage.thread_id.asc(),
                    ChatMessage.canonical_index.asc(),
                    ChatMessage.id.asc(),
                )
            )
        ).all()
    )
    entries: list[RetainedCheckpointAuditEntry] = []
    for assistant in assistants:
        try:
            ref = canonical_ref_from_assistant(
                assistant,
                thread_id=assistant.thread_id,
            )
        except CanonicalCheckpointError:
            entries.append(
                RetainedCheckpointAuditEntry(
                    thread_id=assistant.thread_id,
                    assistant_message_id=assistant.id,
                    checkpoint_id=None,
                    status=RetainedCheckpointStatus.MISSING_REFERENCE,
                )
            )
            continue
        try:
            await checkpoint_history.resolve_canonical_head(
                thread_id=assistant.thread_id,
                assistant_message=assistant,
            )
        except CanonicalCheckpointError:
            status = RetainedCheckpointStatus.MISSING_CHECKPOINT
        else:
            status = RetainedCheckpointStatus.PRESENT
        entries.append(
            RetainedCheckpointAuditEntry(
                thread_id=assistant.thread_id,
                assistant_message_id=assistant.id,
                checkpoint_id=ref.checkpoint_id,
                status=status,
            )
        )
    return RetainedCheckpointAuditReport(entries=tuple(entries))


__all__ = [
    "RetainedCheckpointAuditEntry",
    "RetainedCheckpointAuditReport",
    "RetainedCheckpointPreflightError",
    "RetainedCheckpointStatus",
    "audit_retained_checkpoint_heads",
    "require_retained_checkpoint_heads",
]
