"""Bounded diagnostic for retained SQL heads and the checkpoint store."""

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


MAX_RETAINED_CHECKPOINT_AUDIT_ENTRIES = 500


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
    truncated: bool = False

    @property
    def unsupported(self) -> tuple[RetainedCheckpointAuditEntry, ...]:
        return tuple(
            entry for entry in self.entries if not entry.supports_checkpoint_mutation
        )


class RetainedCheckpointPreflightError(RuntimeError):
    """Compatibility error retained for explicit diagnostic callers."""


def require_retained_checkpoint_heads(
    report: RetainedCheckpointAuditReport,
) -> None:
    """Raise for an explicit developer audit with mutation-unsafe heads."""

    if report.truncated:
        raise RetainedCheckpointPreflightError(
            "Retained checkpoint diagnostic reached its bounded entry limit; "
            "the report is incomplete."
        )
    unsupported = report.unsupported
    if not unsupported:
        return
    sample = ", ".join(
        f"assistant {entry.assistant_message_id} ({entry.status.value})"
        for entry in unsupported[:5]
    )
    raise RetainedCheckpointPreflightError(
        f"Retained checkpoint preflight rejected {len(unsupported)} assistant "
        f"head(s): {sample}. SQL history remains readable; operations selecting "
        "those exact histories will be unavailable."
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
    """Classify a bounded retained-assistant prefix against a configured saver.

    This is an explicit diagnostic, not a process-wide admission gate. Missing
    history remains projectable from SQL and is rejected only when an operation
    selects that exact canonical head.
    """

    audited_assistants = tuple(
        (
            await session.scalars(
                select(ChatMessage)
                .where(ChatMessage.role == ChatMessageRole.ai)
                .order_by(
                    ChatMessage.thread_id.asc(),
                    ChatMessage.canonical_index.asc(),
                    ChatMessage.id.asc(),
                )
                .limit(MAX_RETAINED_CHECKPOINT_AUDIT_ENTRIES + 1)
            )
        ).all()
    )
    truncated = len(audited_assistants) > MAX_RETAINED_CHECKPOINT_AUDIT_ENTRIES
    assistants = audited_assistants[:MAX_RETAINED_CHECKPOINT_AUDIT_ENTRIES]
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
    return RetainedCheckpointAuditReport(
        entries=tuple(entries),
        truncated=truncated,
    )


__all__ = [
    "RetainedCheckpointAuditEntry",
    "RetainedCheckpointAuditReport",
    "RetainedCheckpointPreflightError",
    "RetainedCheckpointStatus",
    "audit_retained_checkpoint_heads",
    "require_retained_checkpoint_heads",
]
