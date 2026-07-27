"""Bounded, content-safe verification for the additive turn-context rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.chat.context.events.registry import context_event_order, is_context_event
from app.chat.context.generated_snapshots import (
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
    hydrate_generated_context_snapshot,
)
from app.chat.context.selection_types import hydrate_chat_selection_snapshots
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


@dataclass(frozen=True, slots=True)
class TurnContextShadowMismatch:
    human_message_id: UUID
    fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TurnContextShadowReport:
    eligible_humans: int
    populated_snapshots: int
    empty_snapshots: int
    consumed_sidecars: int
    anomalies: tuple[TurnContextShadowMismatch, ...]


async def verify_turn_context_snapshots(
    session: AsyncSession,
    *,
    limit: int = 500,
) -> TurnContextShadowReport:
    """Compare legacy facts with private aggregates without reporting content."""

    if limit < 1 or limit > 10_000:
        raise ValueError("turn-context shadow limit must be between 1 and 10000")
    humans = list(
        (
            await session.scalars(
                select(ChatMessage)
                .options(undefer(ChatMessage.turn_context_json))
                .where(
                    ChatMessage.role == ChatMessageRole.human,
                    ChatMessage.is_generated_context.is_(False),
                )
                .order_by(
                    ChatMessage.thread_id,
                    ChatMessage.created_at,
                    ChatMessage.id,
                )
                .limit(limit)
            )
        ).all()
    )
    humans_by_thread: dict[UUID, list[ChatMessage]] = {}
    for human in humans:
        humans_by_thread.setdefault(human.thread_id, []).append(human)

    populated = empty = consumed = 0
    anomalies: list[TurnContextShadowMismatch] = []
    for thread_humans in humans_by_thread.values():
        carry = None
        legacy_ledger: dict[str, object] = {}
        snapshot_ledger: dict[str, object] = {}
        for human in thread_humans:
            sidecars = list(
                (
                    await session.scalars(
                        select(ChatMessage)
                        .where(
                            ChatMessage.thread_id == human.thread_id,
                            ChatMessage.role == ChatMessageRole.context,
                            ChatMessage.is_generated_context.is_(True),
                            ChatMessage.context_human_message_id == human.id,
                        )
                        .order_by(ChatMessage.id)
                    )
                ).all()
            )
            sidecars.sort(
                key=lambda row: (context_event_order(row.context_event), str(row.id))
            )
            consumed += len(sidecars)
            if sidecars:
                populated += 1
            else:
                empty += 1
            fields: list[str] = []
            try:
                actual = TurnContextSnapshotV1.from_metadata(human.turn_context_json)
            except TurnContextSnapshotDecodeError:
                anomalies.append(
                    TurnContextShadowMismatch(human.id, ("turn_context_json",))
                )
                continue
            expected_added = ()
            expected_changed = ()
            expected_mentioned = None
            emitted = None
            for sidecar in sidecars:
                event = sidecar.context_event
                if event == "active_selections":
                    continue
                if not is_context_event(event):
                    fields.append(f"sidecar:{sidecar.id}:context_event")
                    continue
                try:
                    decoded = hydrate_generated_context_snapshot(
                        event,
                        sidecar.metadata_json,
                    )
                except (TypeError, ValueError):
                    fields.append(f"sidecar:{sidecar.id}:metadata_json")
                    continue
                if isinstance(decoded, ProjectDocumentsContextSnapshot):
                    if decoded.event == "project_document_added":
                        expected_added = decoded.project_document_events
                    else:
                        expected_changed = decoded.project_document_events
                elif isinstance(decoded, MentionedStatementsContextSnapshot):
                    expected_mentioned = decoded
                elif isinstance(decoded, ReadingPositionContextSnapshot):
                    emitted = decoded.current_pdf
            if emitted is not None:
                carry = emitted
            try:
                metadata: Any = human.metadata_json or {}
                expected_selections = tuple(
                    hydrate_chat_selection_snapshots(
                        metadata.get("selections", []), require_non_empty=False
                    )
                )
            except (AttributeError, TypeError, ValueError):
                fields.append("metadata_json.selections")
                expected_selections = ()
            comparisons = {
                "frozen_model_context": (
                    actual.frozen_model_context,
                    "\n\n".join(sidecar.content for sidecar in sidecars),
                ),
                "selections": (actual.selections, expected_selections),
                "project_documents_added": (
                    actual.project_documents_added,
                    expected_added,
                ),
                "project_documents_changed": (
                    actual.project_documents_changed,
                    expected_changed,
                ),
                "mentioned_statements": (
                    actual.mentioned_statements,
                    expected_mentioned,
                ),
                "emitted_reading_position": (
                    actual.emitted_reading_position,
                    emitted,
                ),
                "last_announced_reading_position": (
                    actual.last_announced_reading_position,
                    carry,
                ),
            }
            fields.extend(
                field for field, pair in comparisons.items() if pair[0] != pair[1]
            )
            for event in (*expected_added, *expected_changed):
                legacy_ledger[event.snapshot.id] = event.snapshot
            for event in (
                *actual.project_documents_added,
                *actual.project_documents_changed,
            ):
                snapshot_ledger[event.snapshot.id] = event.snapshot
            if legacy_ledger != snapshot_ledger:
                fields.append("fork_prefix_document_ledger")
            if fields:
                anomalies.append(
                    TurnContextShadowMismatch(human.id, tuple(sorted(set(fields))))
                )
    return TurnContextShadowReport(
        eligible_humans=len(humans),
        populated_snapshots=populated,
        empty_snapshots=empty,
        consumed_sidecars=consumed,
        anomalies=tuple(anomalies),
    )
