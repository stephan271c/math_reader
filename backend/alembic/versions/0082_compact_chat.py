"""compact product chat persistence around checkpoint-owned runtime history

Revision ID: 0082_compact_chat
Revises: 0081_drop_sql_observability
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from uuid import UUID
from typing import Any
import warnings

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0082_compact_chat"
down_revision = "0081_drop_sql_observability"
branch_labels = None
depends_on = None

_SUBMITTED_ANCHOR_CHECK = "ck_document_chat_anchors_linked_submitted_selection_index"
_SQLITE_FK_NAMING = {
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s"
}
_PDF_CHAT_CHECKPOINT_THREAD_PREFIX = "pdf_chat_agent_v2:"
_CHECKPOINT_DIAGNOSTIC_LIMIT = 500
_CHECKPOINT_DIAGNOSTIC_SAMPLE_LIMIT = 5


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _anchor_message_fk_name(bind: sa.engine.Connection) -> str:
    for foreign_key in sa.inspect(bind).get_foreign_keys("document_chat_anchors"):
        if foreign_key.get("constrained_columns") == ["message_id"]:
            name = foreign_key.get("name")
            return (
                name
                if isinstance(name, str)
                else "fk_document_chat_anchors_message_id_chat_messages"
            )
    raise RuntimeError("document chat anchor message foreign key is missing")


def _mapping(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RuntimeError(f"{context} must be a JSON object")
    return value


def _compact_selection(value: object, *, context: str) -> dict[str, object]:
    selection = _mapping(value, context=context)
    required = {"document_id", "pages"}
    missing = required - set(selection)
    if missing:
        raise RuntimeError(f"{context} is missing {sorted(missing)[0]}")
    document_id = selection["document_id"]
    pages = selection["pages"]
    if not isinstance(document_id, str) or not document_id.strip():
        raise RuntimeError(f"{context}.document_id must be a nonblank string")
    if not isinstance(pages, list) or not pages:
        raise RuntimeError(f"{context}.pages must be a non-empty array")
    old_text = selection.get("text")
    compact_text = selection.get("selected_text")
    if old_text is not None and compact_text is not None and old_text != compact_text:
        raise RuntimeError(f"{context} has contradictory selected text authorities")
    selected_text = compact_text if compact_text is not None else old_text
    if not isinstance(selected_text, str) or not selected_text.strip():
        raise RuntimeError(f"{context}.selected_text must be a nonblank string")
    title = selection.get("document_title")
    if title is not None and not isinstance(title, str):
        raise RuntimeError(f"{context}.document_title must be a string or null")
    compact = {
        "document_id": document_id,
        "document_title": title,
        "selected_text": selected_text,
        "pages": deepcopy(pages),
    }
    try:
        from app.chat.context.selection_types import (
            compact_chat_selection_from_storage,
        )

        compact_chat_selection_from_storage(compact)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{context} is not a valid compact selection") from exc
    return compact


def _compact_selections(value: object, *, context: str) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise RuntimeError(f"{context} must be a JSON array")
    return [
        _compact_selection(selection, context=f"{context}[{index}]")
        for index, selection in enumerate(value)
    ]


def _human_metadata(
    *,
    message_id: object,
    metadata: object,
    turn_context: object,
) -> dict[str, object] | None:
    public_selections: list[dict[str, object]] | None = None
    if metadata is not None:
        current = _mapping(metadata, context=f"human {message_id} metadata")
        if "selections" in current:
            public_selections = _compact_selections(
                current["selections"], context=f"human {message_id} selections"
            )

    replay_selections: list[dict[str, object]] | None = None
    if turn_context is not None:
        snapshot = _mapping(
            turn_context, context=f"human {message_id} turn_context_json"
        )
        if "selections" in snapshot:
            replay_selections = _compact_selections(
                snapshot["selections"],
                context=f"human {message_id} replay selections",
            )
    if public_selections is not None and replay_selections is not None:
        if len(public_selections) != len(replay_selections):
            raise RuntimeError(
                f"human {message_id} has contradictory selection authorities"
            )
        selections = []
        for public, replay in zip(public_selections, replay_selections, strict=True):
            public_without_title = {
                key: value for key, value in public.items() if key != "document_title"
            }
            replay_without_title = {
                key: value for key, value in replay.items() if key != "document_title"
            }
            if public_without_title != replay_without_title:
                raise RuntimeError(
                    f"human {message_id} has contradictory selection authorities"
                )
            public_title = public["document_title"]
            replay_title = replay["document_title"]
            if (
                public_title is not None
                and replay_title is not None
                and public_title != replay_title
            ):
                raise RuntimeError(
                    f"human {message_id} has contradictory selection authorities"
                )
            selections.append(
                {
                    **public_without_title,
                    "document_title": (
                        public_title if public_title is not None else replay_title
                    ),
                }
            )
    else:
        selections = (
            public_selections if public_selections is not None else replay_selections
        )
    return {"selections": selections} if selections else None


def _assistant_metadata(
    *,
    message_id: object,
    turn_id: object,
    content: object,
    metadata: object,
) -> dict[str, object]:
    if not isinstance(content, str):
        raise RuntimeError(f"assistant {message_id} content must be text")
    current = (
        {}
        if metadata is None
        else dict(_mapping(metadata, context=f"assistant {message_id} metadata"))
    )
    raw_parts = current.get("ui_parts", [])
    if not isinstance(raw_parts, list):
        raise RuntimeError(f"assistant {message_id} ui_parts must be an array")
    parts: list[dict[str, object]] = []
    part_index_map: dict[int, int] = {}
    for index, value in enumerate(raw_parts):
        part = dict(
            _mapping(value, context=f"assistant {message_id} ui_parts[{index}]")
        )
        if part.get("type") == "step-start":
            continue
        part_index_map[index] = len(parts)
        parts.append(part)

    for part in parts:
        if part.get("type") != "data-statement-mention-annotations":
            continue
        data = _mapping(
            part.get("data"), context=f"assistant {message_id} annotation data"
        )
        occurrences = data.get("occurrences")
        if not isinstance(occurrences, list):
            raise RuntimeError(
                f"assistant {message_id} annotation occurrences must be an array"
            )
        remapped: list[dict[str, object]] = []
        for occurrence_value in occurrences:
            occurrence = dict(
                _mapping(
                    occurrence_value,
                    context=f"assistant {message_id} annotation occurrence",
                )
            )
            old_index = occurrence.get("text_part_index")
            if not isinstance(old_index, int) or isinstance(old_index, bool):
                raise RuntimeError(
                    f"assistant {message_id} annotation text index is invalid"
                )
            new_index = part_index_map.get(old_index)
            if new_index is None:
                raise RuntimeError(
                    f"assistant {message_id} annotation references a removed part"
                )
            occurrence["text_part_index"] = new_index
            remapped.append(occurrence)
        part["data"] = {**data, "occurrences": remapped}

    persisted_text = "".join(
        str(part.get("text", "")) for part in parts if part.get("type") == "text"
    )
    if persisted_text and persisted_text != content:
        raise RuntimeError(
            f"assistant {message_id} has contradictory scalar and UI text"
        )
    if content and not persisted_text:
        parts.append({"type": "text", "text": content, "state": "done"})

    compact: dict[str, object] = {}
    if parts:
        compact["ui_parts"] = parts
    if "citation_context" in current:
        compact["citation_context"] = deepcopy(current["citation_context"])

    raw_ref = current.get("canonical_checkpoint")
    checkpoint_id = current.get("checkpoint_id")
    if raw_ref is not None:
        ref = _mapping(raw_ref, context=f"assistant {message_id} canonical_checkpoint")
        nested_id = ref.get("checkpoint_id")
        if (
            checkpoint_id is not None
            and nested_id is not None
            and checkpoint_id != nested_id
        ):
            raise RuntimeError(
                f"assistant {message_id} has contradictory checkpoint ids"
            )
        checkpoint_id = nested_id
        if "turn_id" in ref and str(ref["turn_id"]) != str(turn_id):
            raise RuntimeError(
                f"assistant {message_id} checkpoint turn contradicts its row"
            )
        if "producer_assistant_run_id" in ref and str(
            ref["producer_assistant_run_id"]
        ) != str(message_id):
            raise RuntimeError(
                f"assistant {message_id} checkpoint producer contradicts its row"
            )
    if checkpoint_id is not None:
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise RuntimeError(f"assistant {message_id} checkpoint id is invalid")
        compact["checkpoint_id"] = checkpoint_id
    try:
        from app.chat.context.assistant_metadata import (
            assistant_metadata_from_storage,
        )

        assistant_metadata_from_storage(compact, message_id=UUID(str(message_id)))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"assistant {message_id} compact metadata is invalid"
        ) from exc
    return compact


def _rewrite_messages(bind: sa.engine.Connection) -> None:
    json_type = _json_type(bind.dialect.name)
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("content", sa.Text()),
        sa.column("metadata_json", json_type),
        sa.column("turn_context_json", json_type),
        sa.column("turn_id", sa.Uuid()),
    )
    rows = bind.execute(
        sa.select(
            messages.c.id,
            messages.c.role,
            messages.c.content,
            messages.c.metadata_json,
            messages.c.turn_context_json,
            messages.c.turn_id,
        )
    ).mappings()
    updates: list[tuple[object, str, dict[str, object] | None]] = []
    for row in rows:
        role = str(row["role"])
        if role == "human":
            compact = _human_metadata(
                message_id=row["id"],
                metadata=row["metadata_json"],
                turn_context=row["turn_context_json"],
            )
            updates.append((row["id"], str(row["content"]), compact))
        elif role == "ai":
            compact = _assistant_metadata(
                message_id=row["id"],
                turn_id=row["turn_id"],
                content=row["content"],
                metadata=row["metadata_json"],
            )
            updates.append((row["id"], "", compact))
        else:
            raise RuntimeError(f"chat message {row['id']} has unsupported role {role}")
    for message_id, content, metadata in updates:
        bind.execute(
            messages.update()
            .where(messages.c.id == message_id)
            .values(content=content, metadata_json=metadata)
        )


def _audit_same_database_checkpoint_heads(
    bind: sa.engine.Connection,
) -> bool:
    """Diagnose retained heads when LangGraph tables share Alembic's database.

    ``False`` means the checkpoint store is separate and cannot be diagnosed
    inside this migration. An empty SQL transcript needs no diagnostic.
    """

    json_type = _json_type(bind.dialect.name)
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("metadata_json", json_type),
    )
    audited_rows = list(
        bind.execute(
            sa.select(
                messages.c.id,
                messages.c.thread_id,
                messages.c.metadata_json,
            )
            .where(messages.c.role == "ai")
            .order_by(messages.c.thread_id.asc(), messages.c.id.asc())
            .limit(_CHECKPOINT_DIAGNOSTIC_LIMIT + 1)
        ).mappings()
    )
    truncated = len(audited_rows) > _CHECKPOINT_DIAGNOSTIC_LIMIT
    retained: list[tuple[object, object, str]] = []
    for row in audited_rows[:_CHECKPOINT_DIAGNOSTIC_LIMIT]:
        metadata = _mapping(
            row["metadata_json"], context=f"assistant {row['id']} metadata"
        )
        checkpoint_id = metadata.get("checkpoint_id")
        if checkpoint_id is None:
            continue
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise RuntimeError(f"assistant {row['id']} checkpoint id is invalid")
        retained.append((row["id"], row["thread_id"], checkpoint_id))
    if not retained and not truncated:
        return True

    inspector = sa.inspect(bind)
    if not inspector.has_table("checkpoints"):
        return False
    columns = {column["name"] for column in inspector.get_columns("checkpoints")}
    required_columns = {"thread_id", "checkpoint_ns", "checkpoint_id"}
    if not required_columns <= columns:
        warnings.warn(
            "checkpoint-head diagnostic skipped because the same-database "
            "checkpoints table has an unsupported schema. The migration preserved "
            "retained SQL checkpoint identities; checkpoint-store startup validation "
            "will remain authoritative.",
            RuntimeWarning,
            stacklevel=2,
        )
        return True
    checkpoints = sa.table(
        "checkpoints",
        sa.column("thread_id", sa.Text()),
        sa.column("checkpoint_ns", sa.Text()),
        sa.column("checkpoint_id", sa.Text()),
    )
    available_heads = {
        (row.thread_id, row.checkpoint_id)
        for row in bind.execute(
            sa.select(checkpoints.c.thread_id, checkpoints.c.checkpoint_id).where(
                checkpoints.c.checkpoint_ns == "",
                checkpoints.c.checkpoint_id.in_(
                    [checkpoint_id for _, _, checkpoint_id in retained]
                ),
            )
        )
    }
    missing = [
        (assistant_id, checkpoint_id)
        for assistant_id, thread_id, checkpoint_id in retained
        if (
            f"{_PDF_CHAT_CHECKPOINT_THREAD_PREFIX}{thread_id}",
            checkpoint_id,
        )
        not in available_heads
    ]
    if missing or truncated:
        sample = ", ".join(
            f"assistant {assistant_id} -> {checkpoint_id}"
            for assistant_id, checkpoint_id in missing[
                :_CHECKPOINT_DIAGNOSTIC_SAMPLE_LIMIT
            ]
        )
        sample_detail = f", examples={sample}" if sample else ""
        warnings.warn(
            "checkpoint-head diagnostic completed with "
            f"audited_assistant_count={min(len(audited_rows), _CHECKPOINT_DIAGNOSTIC_LIMIT)}, "
            f"missing_retained_head_count={len(missing)}, truncated={truncated}"
            f"{sample_detail}. The migration preserved retained SQL checkpoint "
            "identities; operations selecting unavailable histories will remain "
            "unsupported.",
            RuntimeWarning,
            stacklevel=2,
        )
    return True


def _remove_write_only_fork_sources(bind: sa.engine.Connection) -> None:
    json_type = _json_type(bind.dialect.name)
    threads = sa.table(
        "chat_threads",
        sa.column("id", sa.Uuid()),
        sa.column("metadata_json", json_type),
    )
    rows = bind.execute(sa.select(threads.c.id, threads.c.metadata_json)).mappings()
    for row in rows:
        raw = row["metadata_json"]
        if raw is None:
            continue
        metadata = dict(_mapping(raw, context=f"thread {row['id']} metadata"))
        metadata.pop("chat_fork_source_thread_id", None)
        metadata.pop("chat_fork_source_message_id", None)
        metadata.pop("context_baseline", None)
        metadata.pop("project_document_snapshot_ledger", None)
        bind.execute(
            threads.update()
            .where(threads.c.id == row["id"])
            .values(metadata_json=metadata or None)
        )


def _audit_submitted_anchors(bind: sa.engine.Connection) -> None:
    """Reject anchor rows that are not exact projections of human attachments."""

    json_type = _json_type(bind.dialect.name)
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("metadata_json", json_type),
    )
    anchors = sa.table(
        "document_chat_anchors",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("message_id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("selection_index", sa.Integer()),
        sa.column("source", sa.String()),
        sa.column("pages_json", json_type),
    )
    message_rows = {
        str(row["id"]): row
        for row in bind.execute(
            sa.select(
                messages.c.id,
                messages.c.thread_id,
                messages.c.role,
                messages.c.metadata_json,
            )
        ).mappings()
    }
    identities: set[tuple[str, int]] = set()
    for anchor in bind.execute(
        sa.select(
            anchors.c.id,
            anchors.c.thread_id,
            anchors.c.message_id,
            anchors.c.document_id,
            anchors.c.selection_index,
            anchors.c.source,
            anchors.c.pages_json,
        ).where(anchors.c.source == "submitted_selection")
    ).mappings():
        message_id = anchor["message_id"]
        selection_index = anchor["selection_index"]
        if (
            message_id is None
            or type(selection_index) is not int
            or selection_index < 0
        ):
            raise RuntimeError(
                f"submitted anchor {anchor['id']} lacks a message selection ordinal"
            )
        identity = (str(message_id), selection_index)
        if identity in identities:
            raise RuntimeError(
                f"submitted anchor {anchor['id']} duplicates a message selection ordinal"
            )
        identities.add(identity)
        message = message_rows.get(str(message_id))
        if (
            message is None
            or str(message["role"]) != "human"
            or str(message["thread_id"]) != str(anchor["thread_id"])
        ):
            raise RuntimeError(
                f"submitted anchor {anchor['id']} is orphaned from its human message"
            )
        metadata = _mapping(
            message["metadata_json"], context=f"human {message_id} metadata"
        )
        selections = metadata.get("selections")
        if not isinstance(selections, list) or selection_index >= len(selections):
            raise RuntimeError(
                f"submitted anchor {anchor['id']} has an invalid selection ordinal"
            )
        selection = _mapping(
            selections[selection_index],
            context=f"human {message_id} selection {selection_index}",
        )
        if str(anchor["document_id"]) != selection.get("document_id"):
            raise RuntimeError(
                f"submitted anchor {anchor['id']} contradicts its selection document"
            )
        if anchor["pages_json"] != selection.get("pages"):
            raise RuntimeError(
                f"submitted anchor {anchor['id']} contradicts its selection pages"
            )


def upgrade() -> None:
    bind = op.get_bind()
    _rewrite_messages(bind)
    if not _audit_same_database_checkpoint_heads(bind):
        warnings.warn(
            "Retained chat heads use a separate checkpoint store; optionally run "
            "app.chat.agent.checkpoint_preflight.audit_retained_checkpoint_heads "
            "for an identity-only compatibility report.",
            RuntimeWarning,
            stacklevel=2,
        )
    _remove_write_only_fork_sources(bind)
    _audit_submitted_anchors(bind)
    bind.execute(
        sa.text(
            "UPDATE document_chat_anchors SET selected_text = NULL "
            "WHERE source = 'submitted_selection'"
        )
    )

    with op.batch_alter_table("chat_messages") as batch:
        batch.drop_index("ix_chat_messages_thread_created_at")
        batch.drop_column("turn_context_json")
        batch.drop_column("created_at")
        batch.drop_column("updated_at")
    with op.batch_alter_table("chat_thread_creation_requests") as batch:
        batch.drop_column("created_at")
        batch.drop_column("updated_at")
    anchor_message_fk_name = _anchor_message_fk_name(bind)
    with op.batch_alter_table(
        "document_chat_anchors",
        naming_convention=(
            _SQLITE_FK_NAMING if bind.dialect.name == "sqlite" else None
        ),
    ) as batch:
        batch.drop_constraint(_SUBMITTED_ANCHOR_CHECK, type_="check")
        batch.create_check_constraint(
            _SUBMITTED_ANCHOR_CHECK,
            "source != 'submitted_selection' "
            "OR (message_id IS NOT NULL AND selection_index IS NOT NULL)",
        )
        batch.drop_constraint(anchor_message_fk_name, type_="foreignkey")
        batch.create_foreign_key(
            anchor_message_fk_name,
            "chat_messages",
            ["message_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch.drop_column("source_offsets_json")
        batch.drop_column("sentence_indices_json")
        batch.drop_column("created_at")
        batch.drop_column("updated_at")


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    json_type = _json_type(dialect_name)
    timestamp = sa.DateTime(timezone=True)
    anchor_message_fk_name = _anchor_message_fk_name(bind)
    with op.batch_alter_table(
        "document_chat_anchors",
        naming_convention=(_SQLITE_FK_NAMING if dialect_name == "sqlite" else None),
    ) as batch:
        batch.drop_constraint(_SUBMITTED_ANCHOR_CHECK, type_="check")
        batch.create_check_constraint(
            _SUBMITTED_ANCHOR_CHECK,
            "source != 'submitted_selection' "
            "OR message_id IS NULL OR selection_index IS NOT NULL",
        )
        batch.drop_constraint(anchor_message_fk_name, type_="foreignkey")
        batch.create_foreign_key(
            anchor_message_fk_name,
            "chat_messages",
            ["message_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.add_column(sa.Column("source_offsets_json", json_type, nullable=True))
        batch.add_column(sa.Column("sentence_indices_json", json_type, nullable=True))
        batch.add_column(
            sa.Column(
                "created_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
        batch.add_column(
            sa.Column(
                "updated_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
    with op.batch_alter_table("chat_thread_creation_requests") as batch:
        batch.add_column(
            sa.Column(
                "created_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
        batch.add_column(
            sa.Column(
                "updated_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
    with op.batch_alter_table("chat_messages") as batch:
        batch.add_column(sa.Column("turn_context_json", json_type, nullable=True))
        batch.add_column(
            sa.Column(
                "created_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
        batch.add_column(
            sa.Column(
                "updated_at", timestamp, server_default=sa.func.now(), nullable=False
            )
        )
        batch.create_index(
            "ix_chat_messages_thread_created_at", ["thread_id", "created_at"]
        )
