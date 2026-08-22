"""migrate assistant external-source artifacts to metadata schema four

Revision ID: 0079_external_chat_artifacts
Revises: 0078_external_references
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from alembic import op
from pydantic import ValidationError
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.chat.context.assistant_metadata import AssistantMessageMetadataV4


revision = "0079_external_chat_artifacts"
down_revision = "0078_external_references"
branch_labels = None
depends_on = None

_VERSION_KEY = "message_schema_version"
_EXTERNAL_PART_TYPE = "data-external-source-tool-result"
_LOCAL_SOURCES = frozenset({"nlab", "stacks", "wikipedia"})
_ENTRY_REQUIRED_FIELDS = frozenset(
    {
        "source",
        "article_id",
        "upstream_source_key",
        "title",
        "canonical_url",
        "section_label_or_tag",
        "exact_model_visible_text",
        "result_kind",
    }
)
_ENTRY_OPTIONAL_FIELDS = frozenset({"canonical_text", "renderer"})

# Content-free retained-database inventory before this migration was authored:
# four assistant schema-v3 rows, zero external-source artifact parts, and zero
# artifact entries. The retained Alembic stamp was 0076, confirming that the
# earlier external-source repair did not transform chat-message JSON. Frozen
# synthetic tests cover legacy local and arXiv artifact shapes absent there.


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _messages(json_type: sa.types.TypeEngine[Any]) -> sa.TableClause:
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("metadata_json", json_type),
    )


def _legacy_external_entry(value: object, *, path: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ValueError(f"{path} must be a JSON object")
    entry = value
    fields = frozenset(entry)
    if not _ENTRY_REQUIRED_FIELDS <= fields or not fields <= (
        _ENTRY_REQUIRED_FIELDS | _ENTRY_OPTIONAL_FIELDS
    ):
        raise ValueError(f"{path} has unknown or missing fields")
    source = entry["source"]
    if source not in {*_LOCAL_SOURCES, "arxiv"}:
        raise ValueError(f"{path}.source is unsupported")
    for name in (
        "source",
        "article_id",
        "upstream_source_key",
        "title",
        "canonical_url",
        "exact_model_visible_text",
        "result_kind",
    ):
        if type(entry[name]) is not str:
            raise ValueError(f"{path}.{name} must be a string")
    if entry["result_kind"] not in {"search", "fetch"}:
        raise ValueError(f"{path}.result_kind is unsupported")
    section = entry["section_label_or_tag"]
    if section is not None and type(section) is not str:
        raise ValueError(f"{path}.section_label_or_tag must be a string or null")
    canonical = entry.get("canonical_text")
    if "canonical_text" in entry and type(canonical) is not str:
        raise ValueError(f"{path}.canonical_text must be a string")
    renderer = entry.get("renderer")
    if renderer is not None and renderer not in {"official", "ar5iv"}:
        raise ValueError(f"{path}.renderer is unsupported")
    return entry


def _migrate_assistant_metadata_v4(value: object) -> dict[str, Any]:
    """Transform one frozen schema-v3 assistant value without legacy fallback."""

    if type(value) is not dict or value.get(_VERSION_KEY) != 3:
        raise ValueError("assistant metadata must be a schema-version-3 JSON object")
    migrated = deepcopy(value)
    migrated[_VERSION_KEY] = 4
    parts = migrated.get("ui_parts")
    removed_external_part = False
    if parts is not None:
        if type(parts) is not list:
            raise ValueError("ui_parts must be a JSON array")
        migrated_parts: list[object] = []
        for part_index, part_value in enumerate(parts):
            if (
                type(part_value) is not dict
                or part_value.get("type") != _EXTERNAL_PART_TYPE
            ):
                migrated_parts.append(part_value)
                continue
            if set(part_value) != {"type", "id", "data"}:
                raise ValueError(
                    f"ui_parts[{part_index}] external artifact has invalid fields"
                )
            data = part_value["data"]
            if type(data) is not dict or not {"result_kind", "entries"} <= set(
                data
            ) <= {
                "result_kind",
                "entries",
                "source_statuses",
            }:
                raise ValueError(
                    f"ui_parts[{part_index}].data has unknown or missing fields"
                )
            entries = data["entries"]
            if type(entries) is not list:
                raise ValueError(
                    f"ui_parts[{part_index}].data.entries must be an array"
                )
            migrated_entries: list[dict[str, Any]] = []
            for entry_index, entry_value in enumerate(entries):
                entry = _legacy_external_entry(
                    entry_value,
                    path=f"ui_parts[{part_index}].data.entries[{entry_index}]",
                )
                if "canonical_text" in entry:
                    migrated_entries.append(entry)
                elif entry["source"] == "arxiv":
                    migrated_entries.append(
                        {**entry, "canonical_text": entry["exact_model_visible_text"]}
                    )
                else:
                    removed_external_part = True
            if migrated_entries:
                migrated_parts.append(
                    {**part_value, "data": {**data, "entries": migrated_entries}}
                )
            else:
                removed_external_part = True
        if migrated_parts:
            migrated["ui_parts"] = migrated_parts
        elif removed_external_part:
            migrated.pop("ui_parts", None)

    try:
        AssistantMessageMetadataV4.model_validate(migrated)
    except ValidationError as exc:
        raise ValueError(
            "transformed assistant metadata is not valid schema version 4"
        ) from exc
    return migrated


def upgrade() -> None:
    bind = op.get_bind()
    messages = _messages(_json_type(bind.dialect.name))
    rows = list(
        bind.execute(
            sa.select(messages.c.id, messages.c.metadata_json)
            .where(messages.c.role == "ai")
            .order_by(messages.c.id)
        )
    )

    updates: list[tuple[object, dict[str, Any]]] = []
    for row in rows:
        try:
            updates.append((row.id, _migrate_assistant_metadata_v4(row.metadata_json)))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"assistant chat message {row.id} cannot migrate to schema version 4"
            ) from exc

    # Audit the complete candidate set before the first write.
    for message_id, metadata in updates:
        bind.execute(
            messages.update()
            .where(messages.c.id == message_id)
            .values(metadata_json=metadata)
        )


def downgrade() -> None:
    raise RuntimeError("0079_external_chat_artifacts is a forward-only data migration")
