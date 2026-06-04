"""canonicalize generated context metadata

Revision ID: 0031_canonicalize_generated_context_metadata
Revises: 0030_add_statement_extraction_parts
Create Date: 2026-06-03 00:00:00.000000
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0031_canonicalize_generated_context_metadata"
down_revision = "0030_add_statement_extraction_parts"
branch_labels = None
depends_on = None

_CONTEXT_IDENTITY_KEYS = frozenset(
    ("generated_context", "context_event", "human_message_id")
)
_PROJECT_DOCUMENT_EVENTS = frozenset(
    ("project_document_added", "project_document_changed")
)
_TEXT_SNAPSHOT_KEYS = ("title", "status")
_DIGEST_SNAPSHOT_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)
_SIMPLIFIED_STATUSES = {
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
}
_OCR_MARKDOWN_STATUSES = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexing_failed",
    "statement_failed",
}


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _chat_messages_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("role", sa.String(length=16)),
        sa.column("metadata_json", json_type),
        sa.column("is_generated_context", sa.Boolean()),
        sa.column("context_event", sa.String(length=64)),
    )


def _model_document_status(
    raw_status: str | None,
    *,
    has_ocr_markdown: bool = False,
) -> str:
    if raw_status in _SIMPLIFIED_STATUSES:
        return raw_status
    if raw_status == "indexed":
        return "fully_indexed"
    if raw_status in _OCR_MARKDOWN_STATUSES or has_ocr_markdown:
        return "ocr_markdown_no_rag_chunks"
    return "no_ocr_markdown"


def _strip_identity(metadata: object) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    return {
        key: value
        for key, value in metadata.items()
        if key not in _CONTEXT_IDENTITY_KEYS
    }


def _coerce_selection(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    if (
        not isinstance(value.get("document_id"), str)
        or not isinstance(value.get("pages"), list)
        or not isinstance(value.get("text"), str)
    ):
        return None
    return dict(value)


def _coerce_reading_position(value: object) -> dict[str, str | None]:
    if not isinstance(value, dict):
        return {"current_pdf_name": None, "document_id": None}
    current_pdf_name = value.get("current_pdf_name")
    document_id = value.get("document_id")
    return {
        "current_pdf_name": current_pdf_name
        if isinstance(current_pdf_name, str)
        else None,
        "document_id": document_id if isinstance(document_id, str) else None,
    }


def _coerce_current_pdf_page(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("document_id")
    page_index = value.get("page_index")
    page_number = value.get("page_number")
    if (
        not isinstance(document_id, str)
        or not _is_strict_int(page_index)
        or not _is_strict_int(page_number)
    ):
        return None
    page: dict[str, Any] = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_number,
    }
    for key in ("markdown_start_line", "markdown_end_line"):
        if key not in value:
            continue
        candidate = value.get(key)
        if _is_strict_int(candidate) or candidate is None:
            page[key] = candidate
    for key in ("mapping_method", "confidence"):
        if key not in value:
            continue
        candidate = value.get(key)
        if isinstance(candidate, str) or candidate is None:
            page[key] = candidate
    return page


def _coerce_snapshot(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
    ):
        return None
    snapshot: dict[str, Any] = {
        "id": document_id,
        "title": title,
        "status": status,
    }
    for key in _DIGEST_SNAPSHOT_KEYS:
        candidate = value.get(key)
        if candidate is not None and not isinstance(candidate, str):
            return None
        snapshot[key] = candidate
    return snapshot


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _coerce_project_document_item(
    value: object,
    *,
    snapshot: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
    ):
        return None
    item: dict[str, Any] = {
        "id": document_id,
        "title": title,
    }
    item["status"] = _model_document_status(
        status,
        has_ocr_markdown=bool(
            snapshot and isinstance(snapshot.get("ocr_markdown_sha256"), str)
        ),
    )
    is_current = value.get("is_current")
    item["is_current"] = is_current if isinstance(is_current, bool) else False
    return item


def _coerce_project_document_event(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    snapshot = _coerce_snapshot(value.get("snapshot"))
    item = _coerce_project_document_item(value.get("item"), snapshot=snapshot)
    if item is None or snapshot is None:
        return None
    return {"item": item, "snapshot": snapshot}


def _coerce_project_document_events(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    raw_events = metadata.get("project_document_events")
    if isinstance(raw_events, list):
        return [
            event
            for raw_event in raw_events
            if (event := _coerce_project_document_event(raw_event)) is not None
        ]

    raw_items = metadata.get("project_documents")
    raw_snapshots = metadata.get("project_document_snapshots")
    if isinstance(raw_items, list) and isinstance(raw_snapshots, list):
        events: list[dict[str, Any]] = []
        for raw_item, raw_snapshot in zip(raw_items, raw_snapshots, strict=False):
            snapshot = _coerce_snapshot(raw_snapshot)
            item = _coerce_project_document_item(raw_item, snapshot=snapshot)
            if item is not None and snapshot is not None:
                events.append({"item": item, "snapshot": snapshot})
        return events

    snapshot = _coerce_snapshot(metadata.get("project_document_snapshot"))
    item = _coerce_project_document_item(
        metadata.get("project_document"),
        snapshot=snapshot,
    )
    if item is None or snapshot is None:
        return []
    return [{"item": item, "snapshot": snapshot}]


def _coerce_mentioned_statements(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(statement) for statement in value if isinstance(statement, dict)]


def _canonical_metadata(event: object, metadata: object) -> dict[str, Any]:
    stripped = _strip_identity(metadata)
    try:
        if event == "active_selection":
            selection = _coerce_selection(stripped.get("selection"))
            return {"selection": selection} if selection is not None else {}
        if event == "reading_position":
            return {
                "reading_position": _coerce_reading_position(
                    stripped.get("reading_position")
                ),
                "current_pdf_page": _coerce_current_pdf_page(
                    stripped.get("current_pdf_page")
                ),
            }
        if event in _PROJECT_DOCUMENT_EVENTS:
            return {
                "project_document_events": _coerce_project_document_events(stripped)
            }
        if event == "mentioned_statements":
            return {
                "mentioned_statements": _coerce_mentioned_statements(
                    stripped.get("mentioned_statements")
                )
            }
    except Exception:
        return stripped
    return stripped


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    messages = _chat_messages_table(json_type)

    rows = bind.execute(
        sa.select(
            messages.c.id,
            messages.c.metadata_json,
            messages.c.context_event,
        ).where(
            messages.c.role == "context",
            messages.c.is_generated_context.is_(True),
        )
    )
    for row in rows:
        metadata = _canonical_metadata(row.context_event, row.metadata_json)
        bind.execute(
            messages.update()
            .where(messages.c.id == row.id)
            .values(metadata_json=metadata)
        )


def downgrade() -> None:
    # Irreversible data migration: historical generated-context metadata shapes
    # cannot be reconstructed after canonicalization.
    pass
