"""add and backfill human-owned turn context snapshots

Revision ID: 0049_human_turn_context
Revises: 0048_chat_thread_creation
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotV1,
)
from app.statement_index.types import MentionedStatementSnapshot


revision = "0049_human_turn_context"
down_revision = "0048_chat_thread_creation"
branch_labels = None
depends_on = None

_EVENT_ORDER = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selections": 4,
}


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _messages(
    json_type: sa.types.TypeEngine[Any],
    *,
    include_turn_context: bool,
) -> sa.TableClause:
    columns = [
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("content", sa.Text()),
        sa.column("metadata_json", json_type),
        sa.column("turn_id", sa.Uuid()),
        sa.column("is_generated_context", sa.Boolean()),
        sa.column("context_event", sa.String(length=64)),
        sa.column("context_human_message_id", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    ]
    if include_turn_context:
        columns.append(sa.column("turn_context_json", json_type))
    return sa.table("chat_messages", *columns)


def _human_selections(metadata: object) -> tuple[Any, ...]:
    if metadata is None:
        return ()
    if not isinstance(metadata, dict):
        raise ValueError("human metadata is not an object")
    raw = metadata.get("selections", [])
    if not isinstance(raw, list):
        raise ValueError("human selections are not an array")
    return tuple(
        ChatSelectionSnapshot.model_validate(selection, extra="ignore")
        for selection in raw
    )


def _decode_sidecar(event: str, metadata: object) -> object:
    if not isinstance(metadata, dict):
        raise TypeError("generated context metadata must be an object")
    if event in {"project_document_added", "project_document_changed"}:
        if set(metadata) != {"project_document_events"}:
            raise TypeError("project document context has invalid keys")
        raw_events = metadata["project_document_events"]
        if not isinstance(raw_events, list) or not raw_events:
            raise TypeError("project document context must be non-empty")
        return tuple(
            ProjectDocumentContextEvent.from_metadata(raw_event)
            for raw_event in raw_events
        )
    if event == "mentioned_statements":
        if set(metadata) != {
            "document_id",
            "document_title",
            "mentioned_statements",
        }:
            raise TypeError("mentioned statement context has invalid keys")
        raw_statements = metadata["mentioned_statements"]
        if not isinstance(raw_statements, list) or not raw_statements:
            raise TypeError("mentioned statement context must be non-empty")
        return MentionedStatementsContext(
            document_id=metadata["document_id"],
            document_title=metadata["document_title"],
            mentioned_statements=tuple(
                MentionedStatementSnapshot.from_metadata(raw_statement)
                for raw_statement in raw_statements
            ),
        )
    if event == "reading_position":
        if set(metadata) != {"current_pdf"}:
            raise TypeError("reading position context has invalid keys")
        return CurrentPdfContext.from_metadata(
            metadata["current_pdf"],
            context="generated reading-position event",
        )
    raise TypeError(f"unsupported sidecar event {event!r}")


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    # Preflight before schema or data mutation. This also makes failure clean on
    # SQLite, whose ALTER TABLE is non-transactional in Alembic's test lane.
    messages = _messages(json_type, include_turn_context=False)
    rows = list(
        bind.execute(
            sa.select(messages).order_by(
                messages.c.thread_id,
                messages.c.created_at,
                messages.c.id,
            )
        ).mappings()
    )
    humans = {
        row["id"]: row
        for row in rows
        if row["role"] == "human" and row["is_generated_context"] is False
    }
    generated = [
        row
        for row in rows
        if row["is_generated_context"] is True or row["role"] == "context"
    ]
    anomalies: list[str] = []
    sidecars_by_human: dict[object, list[dict[str, Any]]] = defaultdict(list)

    for row in generated:
        message_id = row["id"]
        owner_id = row["context_human_message_id"]
        owner = humans.get(owner_id)
        if row["role"] != "context" or row["is_generated_context"] is not True:
            anomalies.append(f"message={message_id} field=generated_role")
            continue
        if owner is None:
            anomalies.append(f"message={message_id} owner={owner_id} field=owner")
            continue
        if owner["thread_id"] != row["thread_id"]:
            anomalies.append(f"message={message_id} owner={owner_id} field=thread_id")
            continue
        if owner["turn_id"] is None or owner["turn_id"] != row["turn_id"]:
            anomalies.append(f"message={message_id} owner={owner_id} field=turn_id")
            continue
        event = row["context_event"]
        if event not in _EVENT_ORDER:
            anomalies.append(f"message={message_id} field=context_event")
            continue
        sidecars_by_human[owner_id].append(row)

    decoded_by_human: dict[object, dict[str, object]] = {}
    for human_id, sidecars in sidecars_by_human.items():
        counts = Counter(row["context_event"] for row in sidecars)
        for event, count in counts.items():
            if count > 1:
                anomalies.append(
                    f"human={human_id} field=context_event event={event} count={count}"
                )
        decoded: dict[str, object] = {}
        for row in sidecars:
            event = row["context_event"]
            if event == "active_selections":
                # Selection facts are human-owned. Historical selection sidecar
                # metadata was intentionally nullable and is not an authority.
                continue
            try:
                decoded[event] = _decode_sidecar(event, row["metadata_json"])
            except (TypeError, ValueError) as exc:
                anomalies.append(
                    f"message={row['id']} field=metadata_json error={type(exc).__name__}"
                )
        decoded_by_human[human_id] = decoded

    selections_by_human: dict[object, tuple[Any, ...]] = {}
    for human_id, human in humans.items():
        try:
            selections_by_human[human_id] = _human_selections(human["metadata_json"])
        except (TypeError, ValueError) as exc:
            anomalies.append(
                f"human={human_id} field=metadata_json.selections error={type(exc).__name__}"
            )

    if anomalies:
        sample = "; ".join(anomalies[:25])
        raise RuntimeError(
            f"turn-context backfill preflight found {len(anomalies)} anomalies: {sample}"
        )

    eligible = populated = empty = consumed = 0
    updates: list[tuple[object, dict[str, Any]]] = []
    humans_by_thread: dict[object, list[dict[str, Any]]] = defaultdict(list)
    for human in humans.values():
        humans_by_thread[human["thread_id"]].append(human)

    for thread_humans in humans_by_thread.values():
        last_announced = None
        for human in sorted(
            thread_humans,
            key=lambda row: (row["created_at"], str(row["id"])),
        ):
            eligible += 1
            human_id = human["id"]
            sidecars = sorted(
                sidecars_by_human.get(human_id, []),
                key=lambda row: (
                    _EVENT_ORDER[row["context_event"]],
                    str(row["id"]),
                ),
            )
            decoded = decoded_by_human.get(human_id, {})
            added = decoded.get("project_document_added")
            changed = decoded.get("project_document_changed")
            mentioned = decoded.get("mentioned_statements")
            reading = decoded.get("reading_position")
            if added is not None and not isinstance(added, tuple):
                raise RuntimeError(f"human={human_id} field=project_documents_added")
            if changed is not None and not isinstance(changed, tuple):
                raise RuntimeError(f"human={human_id} field=project_documents_changed")
            if mentioned is not None and not isinstance(
                mentioned, MentionedStatementsContext
            ):
                raise RuntimeError(f"human={human_id} field=mentioned_statements")
            if reading is not None and not isinstance(reading, CurrentPdfContext):
                raise RuntimeError(f"human={human_id} field=emitted_reading_position")
            emitted = reading
            if emitted is not None:
                last_announced = emitted
            snapshot = dict(
                TurnContextSnapshotV1(
                    frozen_model_context="\n\n".join(
                        row["content"] for row in sidecars
                    ),
                    selections=selections_by_human[human_id],
                    project_documents_added=(
                        () if added is None else added
                    ),
                    project_documents_changed=(
                        () if changed is None else changed
                    ),
                    mentioned_statements=mentioned,
                    emitted_reading_position=emitted,
                    last_announced_reading_position=last_announced,
                ).to_metadata()
            )
            updates.append((human_id, snapshot))
            if sidecars:
                populated += 1
            else:
                empty += 1
            consumed += len(sidecars)

    op.add_column(
        "chat_messages",
        sa.Column("turn_context_json", json_type, nullable=True),
    )
    messages_with_context = _messages(json_type, include_turn_context=True)
    for human_id, snapshot in updates:
        bind.execute(
            messages_with_context.update()
            .where(messages_with_context.c.id == human_id)
            .values(turn_context_json=snapshot)
        )

    print(
        "turn-context backfill: "
        f"eligible_humans={eligible} populated_snapshots={populated} "
        f"empty_snapshots={empty} consumed_sidecars={consumed} anomalies=0"
    )


def downgrade() -> None:
    op.drop_column("chat_messages", "turn_context_json")
