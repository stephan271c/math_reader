"""canonicalize generated context metadata

Revision ID: 0031_canonicalize_generated_context_metadata
Revises: 0030_add_statement_extraction_parts
Create Date: 2026-06-03 00:00:00.000000
"""

from __future__ import annotations

import math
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
_KNOWN_CONTEXT_EVENTS = frozenset(
    (
        "active_selection",
        "reading_position",
        "project_document_added",
        "project_document_changed",
        "mentioned_statements",
    )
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
_SELECTION_EXPANSION_KEYS = frozenset(
    (
        "original_offsets",
        "expanded_offsets",
        "threshold",
        "expanded_statement_indices",
        "expanded_statement_names",
    )
)
_SELECTION_OFFSET_RANGE_KEYS = frozenset(("start", "end"))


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
    selection: dict[str, Any] = {
        "document_id": value["document_id"],
        "pages": [],
        "text": value["text"],
    }
    for raw_page in value["pages"]:
        page = _coerce_selection_page(raw_page)
        if page is None:
            return None
        selection["pages"].append(page)
    for key in ("document_title", "raw_pdf_text"):
        if key not in value:
            continue
        candidate = value.get(key)
        if candidate is not None and not isinstance(candidate, str):
            return None
        selection[key] = candidate
    if "statements" in value:
        statements = _coerce_selection_statements(value.get("statements"))
        if statements is None:
            return None
        selection["statements"] = statements
    if "selection_expansion" in value:
        expansion = _coerce_selection_expansion(value.get("selection_expansion"))
        if expansion is None and value.get("selection_expansion") is not None:
            return None
        selection["selection_expansion"] = expansion
    if "debug_metrics" in value:
        debug_metrics = value.get("debug_metrics")
        if debug_metrics is not None and not isinstance(debug_metrics, dict):
            return None
        selection["debug_metrics"] = (
            dict(debug_metrics) if isinstance(debug_metrics, dict) else None
        )
    return selection


def _coerce_selection_page(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    page_index = value.get("page_index")
    rects = value.get("rects")
    if not _is_strict_int(page_index) or not isinstance(rects, list):
        return None
    clean_rects: list[dict[str, float]] = []
    for raw_rect in rects:
        rect = _coerce_selection_rect(raw_rect)
        if rect is None:
            return None
        clean_rects.append(rect)
    return {"page_index": page_index, "rects": clean_rects}


def _coerce_selection_rect(value: object) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    rect: dict[str, float] = {}
    for key in ("x0", "y0", "x1", "y1"):
        candidate = _coerce_number(value.get(key))
        if candidate is None:
            return None
        rect[key] = candidate
    return rect


def _coerce_selection_statements(value: object) -> list[dict[str, Any]] | None:
    if not isinstance(value, list):
        return None
    statements: list[dict[str, Any]] = []
    for raw_statement in value:
        statement = _coerce_selection_statement(raw_statement)
        if statement is None:
            return None
        statements.append(statement)
    return statements


def _coerce_selection_statement(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    statement_index = value.get("statement_index")
    name = value.get("name")
    if not _is_strict_int(statement_index) or not isinstance(name, str):
        return None
    statement: dict[str, Any] = {
        "statement_index": statement_index,
        "name": name,
    }
    for key in ("statement_type", "author_label", "system_number"):
        if key not in value:
            continue
        candidate = value.get(key)
        if candidate is not None and not isinstance(candidate, str):
            return None
        statement[key] = candidate
    if "labels" in value:
        labels = value.get("labels")
        if not isinstance(labels, list) or not all(
            isinstance(label, dict) for label in labels
        ):
            return None
        statement["labels"] = [dict(label) for label in labels]
    for key in ("references", "used_by"):
        if key not in value:
            continue
        indices = _coerce_strict_int_list(value.get(key))
        if indices is None:
            return None
        statement[key] = indices
    for key in ("reference_names", "used_by_names", "matched_parts"):
        if key not in value:
            continue
        strings = _coerce_required_string_list(value.get(key))
        if strings is None:
            return None
        statement[key] = strings
    if "coverage" in value:
        coverage = value.get("coverage")
        if coverage is not None:
            coverage = _coerce_number(coverage)
            if coverage is None:
                return None
        statement["coverage"] = coverage
    return statement


def _coerce_selection_expansion(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return None
    if not frozenset(value).issubset(_SELECTION_EXPANSION_KEYS):
        return None
    original_offsets = _coerce_selection_offset_range(value.get("original_offsets"))
    expanded_offsets = _coerce_selection_offset_range(value.get("expanded_offsets"))
    threshold = _coerce_finite_number(value.get("threshold"))
    expanded_indices = _coerce_non_negative_strict_int_list(
        value.get("expanded_statement_indices")
    )
    if (
        original_offsets is None
        or expanded_offsets is None
        or threshold is None
        or expanded_indices is None
    ):
        return None
    expansion: dict[str, Any] = {
        "original_offsets": original_offsets,
        "expanded_offsets": expanded_offsets,
        "threshold": threshold,
        "expanded_statement_indices": expanded_indices,
    }
    if "expanded_statement_names" in value:
        names = _coerce_required_string_list(value.get("expanded_statement_names"))
        if names is None:
            return None
        expansion["expanded_statement_names"] = names
    return expansion


def _coerce_selection_offset_range(value: object) -> dict[str, int | None] | None:
    if not isinstance(value, dict) or frozenset(value) != _SELECTION_OFFSET_RANGE_KEYS:
        return None
    start = value.get("start")
    end = value.get("end")
    if (start is not None and not _is_strict_int(start)) or (
        end is not None and not _is_strict_int(end)
    ):
        return None
    if start is None and end is None:
        return {"start": start, "end": end}
    if start is None or end is None:
        return None
    if start < 0 or end < 0:
        return None
    if end <= start:
        return None
    return {"start": start, "end": end}


def _coerce_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _coerce_finite_number(value: object) -> float | None:
    number = _coerce_number(value)
    if number is None or not math.isfinite(number):
        return None
    return number


def _coerce_strict_int_list(value: object) -> list[int] | None:
    if not isinstance(value, list):
        return None
    if not all(_is_strict_int(item) for item in value):
        return None
    return list(value)


def _coerce_non_negative_strict_int_list(value: object) -> list[int] | None:
    indices = _coerce_strict_int_list(value)
    if indices is None or any(index < 0 for index in indices):
        return None
    return indices


def _coerce_required_string_list(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return list(value)


def _coerce_filtered_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _optional_string_field(
    metadata: dict[str, Any],
    key: str,
) -> tuple[bool, str | None]:
    if key not in metadata:
        return True, None
    candidate = metadata[key]
    if candidate is None or isinstance(candidate, str):
        return True, candidate
    return False, None


def _optional_strict_int_field(
    metadata: dict[str, Any],
    key: str,
) -> tuple[bool, int | None]:
    if key not in metadata:
        return True, None
    candidate = metadata[key]
    if candidate is None:
        return True, None
    if _is_strict_int(candidate):
        return True, int(candidate)
    return False, None


def _coerce_reading_position(value: object) -> dict[str, str | None] | None:
    if not isinstance(value, dict):
        return None
    current_pdf_name_valid, current_pdf_name = _optional_string_field(
        value,
        "current_pdf_name",
    )
    document_id_valid, document_id = _optional_string_field(value, "document_id")
    if not current_pdf_name_valid or not document_id_valid:
        return None
    return {
        "current_pdf_name": current_pdf_name,
        "document_id": document_id,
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


def _coerce_mentioned_statement(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("document_id")
    document_title = value.get("document_title")
    statement_index = value.get("statement_index")
    name = value.get("name")
    if (
        not isinstance(document_id, str)
        or not isinstance(document_title, str)
        or not _is_strict_int(statement_index)
        or not isinstance(name, str)
    ):
        return None
    line_fields: dict[str, int | None] = {}
    for key in (
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    ):
        valid, line = _optional_strict_int_field(value, key)
        if not valid:
            return None
        line_fields[key] = line
    return {
        "document_id": document_id,
        "document_title": document_title,
        "statement_index": statement_index,
        "name": name,
        "reference_names": _coerce_filtered_string_list(value.get("reference_names")),
        "used_by_names": _coerce_filtered_string_list(value.get("used_by_names")),
        "markdown_start_line": line_fields["markdown_start_line"],
        "markdown_end_line": line_fields["markdown_end_line"],
        "proof_markdown_start_line": line_fields["proof_markdown_start_line"],
        "proof_markdown_end_line": line_fields["proof_markdown_end_line"],
    }


def _coerce_mentioned_statements(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        statement
        for item in value
        if (statement := _coerce_mentioned_statement(item)) is not None
    ]


def _canonical_metadata(event: object, metadata: object) -> dict[str, Any]:
    stripped = _strip_identity(metadata)
    if event == "active_selection":
        selection = _coerce_selection(stripped.get("selection"))
        return {"selection": selection} if selection is not None else {}
    if event == "reading_position":
        reading_position = _coerce_reading_position(stripped.get("reading_position"))
        if reading_position is None:
            return {}
        return {
            "reading_position": reading_position,
            "current_pdf_page": _coerce_current_pdf_page(
                stripped.get("current_pdf_page")
            ),
        }
    if event in _PROJECT_DOCUMENT_EVENTS:
        return {"project_document_events": _coerce_project_document_events(stripped)}
    if event == "mentioned_statements":
        return {
            "mentioned_statements": _coerce_mentioned_statements(
                stripped.get("mentioned_statements")
            )
        }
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
            messages.c.context_event.in_(_KNOWN_CONTEXT_EVENTS),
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
