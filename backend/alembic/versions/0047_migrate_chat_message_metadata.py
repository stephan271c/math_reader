"""migrate historical visible chat message metadata

Revision ID: 0047_chat_message_metadata
Revises: 0046_statement_location
Create Date: 2026-07-26 00:00:00.000000
"""

from __future__ import annotations

import math
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0047_chat_message_metadata"
down_revision = "0046_statement_location"
branch_labels = None
depends_on = None


_MESSAGE_SCHEMA_VERSION_KEY = "message_schema_version"
_MESSAGE_SCHEMA_VERSION = 1
_ASSISTANT_PUBLIC_KEYS = frozenset({"ui_parts", "citation_context"})
_TOOL_PART_TYPES = frozenset(
    {
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
    }
)
_DATA_PART_TYPES = frozenset({"data-statement-search-source", "data-rag-sources"})


def _json_type(dialect_name: str):
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _messages_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("metadata_json", json_type),
        sa.column("is_generated_context", sa.Boolean()),
    )


def _require_object(value: object, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{context} is not an object")
    return value


def _require_non_blank_string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"{context} is not a non-blank string")
    return value


def _require_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise RuntimeError(f"{context} is not an array")
    return value


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_selection(value: object) -> None:
    selection = _require_object(value, context="stored chat selection")
    _require_non_blank_string(
        selection.get("document_id"),
        context="stored chat selection document ID",
    )
    document_title = selection.get("document_title")
    if document_title is not None and not isinstance(document_title, str):
        raise RuntimeError("stored chat selection document title is invalid")
    _require_non_blank_string(
        selection.get("text"),
        context="stored chat selection text",
    )
    pages = _require_list(
        selection.get("pages"),
        context="stored chat selection pages",
    )
    if not pages:
        raise RuntimeError("stored chat selection pages are empty")
    for page_index, raw_page in enumerate(pages):
        page = _require_object(
            raw_page,
            context=f"stored chat selection page {page_index}",
        )
        stored_page_index = page.get("page_index")
        if (
            not isinstance(stored_page_index, int)
            or isinstance(stored_page_index, bool)
            or stored_page_index < 0
        ):
            raise RuntimeError(
                f"stored chat selection page {page_index} index is invalid"
            )
        rects = _require_list(
            page.get("rects"),
            context=f"stored chat selection page {page_index} rectangles",
        )
        if not rects:
            raise RuntimeError(
                f"stored chat selection page {page_index} rectangles are empty"
            )
        for rect_index, raw_rect in enumerate(rects):
            rect = _require_object(
                raw_rect,
                context=(
                    f"stored chat selection page {page_index} rectangle {rect_index}"
                ),
            )
            coordinates = tuple(rect.get(name) for name in ("x0", "y0", "x1", "y1"))
            if not all(_is_finite_number(coordinate) for coordinate in coordinates):
                raise RuntimeError(
                    f"stored chat selection page {page_index} "
                    f"rectangle {rect_index} coordinates are invalid"
                )
            x0, y0, x1, y1 = coordinates
            if float(x1) <= float(x0) or float(y1) <= float(y0):
                raise RuntimeError(
                    f"stored chat selection page {page_index} "
                    f"rectangle {rect_index} has no positive area"
                )


def _validate_tool_part(part: dict[str, Any], *, index: int) -> None:
    part_type = part["type"]
    _require_non_blank_string(
        part.get("toolCallId"),
        context=f"stored assistant UI part {index} tool call ID",
    )
    if not isinstance(part.get("title"), str):
        raise RuntimeError(f"stored assistant UI part {index} title is invalid")
    state = part.get("state")
    if state not in {"input-available", "output-available", "output-error"}:
        raise RuntimeError(f"stored assistant UI part {index} state is invalid")
    _require_object(
        part.get("input"),
        context=f"stored assistant UI part {index} input",
    )
    if state == "output-error" and not isinstance(part.get("errorText"), str):
        raise RuntimeError(f"stored assistant UI part {index} error text is invalid")
    if state != "output-available":
        return
    if "output" not in part:
        raise RuntimeError(f"stored assistant UI part {index} has no output")
    output = part["output"]
    if part_type in {
        "tool-list_project_documents",
        "tool-retrieve_project_context",
    }:
        _require_list(
            output,
            context=f"stored assistant UI part {index} output",
        )
    elif part_type == "tool-read_file":
        _require_object(
            output,
            context=f"stored assistant UI part {index} output",
        )
    elif output is not None:
        _require_object(
            output,
            context=f"stored assistant UI part {index} output",
        )


def _validate_data_part(part: dict[str, Any], *, index: int) -> None:
    if "id" in part:
        _require_non_blank_string(
            part["id"],
            context=f"stored assistant UI part {index} ID",
        )
    data = _require_object(
        part.get("data"),
        context=f"stored assistant UI part {index} data",
    )
    _require_non_blank_string(
        data.get("toolCallId"),
        context=f"stored assistant UI part {index} data tool call ID",
    )
    collection_key = (
        "targets" if part["type"] == "data-statement-search-source" else "sources"
    )
    items = _require_list(
        data.get(collection_key),
        context=f"stored assistant UI part {index} data {collection_key}",
    )
    if not all(isinstance(item, dict) for item in items):
        raise RuntimeError(
            f"stored assistant UI part {index} data {collection_key} "
            "contains a non-object"
        )


def _validate_ui_parts(value: object) -> None:
    parts = _require_list(value, context="stored assistant UI parts")
    if not parts:
        raise RuntimeError("stored assistant UI parts are empty")
    for index, raw_part in enumerate(parts):
        part = _require_object(
            raw_part,
            context=f"stored assistant UI part {index}",
        )
        part_type = part.get("type")
        if part_type == "step-start":
            continue
        if part_type in _TOOL_PART_TYPES:
            _validate_tool_part(part, index=index)
            continue
        if part_type in _DATA_PART_TYPES:
            _validate_data_part(part, index=index)
            continue
        raise RuntimeError(
            f"stored assistant UI part {index} type {part_type!r} is unsupported"
        )


def _validate_citation_context(value: object) -> None:
    citation_context = _require_object(
        value,
        context="stored assistant citation context",
    )
    if "current_pdf_document_id" not in citation_context:
        raise RuntimeError(
            "stored assistant citation context has no current PDF document ID"
        )
    document_id = citation_context["current_pdf_document_id"]
    if document_id is not None:
        _require_non_blank_string(
            document_id,
            context="stored assistant citation document ID",
        )


def _migrate_human_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    has_singular_selection = "selection" in metadata
    has_plural_selections = "selections" in metadata
    if not has_singular_selection and not has_plural_selections:
        return None
    if has_singular_selection and has_plural_selections:
        raise RuntimeError("stored human metadata has both selection shapes")

    schema_version = metadata.get(_MESSAGE_SCHEMA_VERSION_KEY)
    if _MESSAGE_SCHEMA_VERSION_KEY in metadata:
        if schema_version != _MESSAGE_SCHEMA_VERSION:
            raise RuntimeError(
                f"stored human metadata has unsupported schema version {schema_version!r}"
            )
        if has_singular_selection:
            raise RuntimeError("versioned human metadata still uses singular selection")
        return None

    if has_singular_selection:
        selections: list[object] = [metadata["selection"]]
    else:
        selections = _require_list(
            metadata["selections"],
            context="stored human selections",
        )
        if not selections:
            raise RuntimeError("stored human selections are empty")
    for selection in selections:
        _validate_selection(selection)

    migrated = dict(metadata)
    migrated.pop("selection", None)
    migrated["selections"] = selections
    migrated[_MESSAGE_SCHEMA_VERSION_KEY] = _MESSAGE_SCHEMA_VERSION
    return migrated


def _migrate_assistant_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    if not _ASSISTANT_PUBLIC_KEYS.intersection(metadata):
        return None
    if _MESSAGE_SCHEMA_VERSION_KEY in metadata:
        schema_version = metadata[_MESSAGE_SCHEMA_VERSION_KEY]
        if schema_version != _MESSAGE_SCHEMA_VERSION:
            raise RuntimeError(
                "stored assistant metadata has unsupported schema version "
                f"{schema_version!r}"
            )
        return None

    if "ui_parts" in metadata:
        _validate_ui_parts(metadata["ui_parts"])
    if "citation_context" in metadata:
        _validate_citation_context(metadata["citation_context"])

    migrated = dict(metadata)
    migrated[_MESSAGE_SCHEMA_VERSION_KEY] = _MESSAGE_SCHEMA_VERSION
    return migrated


def upgrade() -> None:
    bind = op.get_bind()
    messages = _messages_table(_json_type(bind.dialect.name))
    rows = bind.execute(
        sa.select(
            messages.c.id,
            messages.c.role,
            messages.c.metadata_json,
        ).where(
            messages.c.role.in_(("human", "ai")),
            messages.c.is_generated_context.is_(False),
        )
    )

    updates: list[tuple[object, dict[str, Any]]] = []
    for row in rows:
        metadata = row.metadata_json
        if not isinstance(metadata, dict):
            continue
        try:
            migrated = (
                _migrate_human_metadata(metadata)
                if row.role == "human"
                else _migrate_assistant_metadata(metadata)
            )
        except RuntimeError as exc:
            raise RuntimeError(f"chat message {row.id}: {exc}") from exc
        if migrated is not None:
            updates.append((row.id, migrated))

    for message_id, metadata in updates:
        bind.execute(
            messages.update()
            .where(messages.c.id == message_id)
            .values(metadata_json=metadata)
        )


def downgrade() -> None:
    raise RuntimeError("0047_chat_message_metadata is a forward-only data migration")
