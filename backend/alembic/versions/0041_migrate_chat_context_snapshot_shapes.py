"""migrate chat context snapshot shapes

Revision ID: 0041_chat_context_snapshot_shapes
Revises: 0040_drop_document_chunk_run_provenance
Create Date: 2026-07-18 00:00:00.000000
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0041_chat_context_snapshot_shapes"
down_revision = "0040_drop_document_chunk_run_provenance"
branch_labels = None
depends_on = None

_BASELINE_V2_KEYS = frozenset(
    {
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdf",
    }
)
_PROJECT_DOCUMENTS_KEYS = frozenset(
    {"total_count", "rendered_count", "truncated", "items"}
)
_PROJECT_DOCUMENT_ITEM_KEYS = frozenset({"id", "title", "status", "is_current"})
_PROJECT_DOCUMENT_EVENT_KEYS = frozenset({"item", "snapshot"})
_PROJECT_DOCUMENT_SNAPSHOT_KEYS = frozenset(
    {
        "id",
        "title",
        "status",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    }
)
_PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)
_MODEL_DOCUMENT_STATUSES = frozenset(
    {"no_ocr_markdown", "ocr_markdown_no_rag_chunks", "fully_indexed"}
)
_CURRENT_PDF_KEYS = frozenset({"name", "document_id", "page"})
_CURRENT_PDF_PAGE_KEYS = frozenset({"page_index", "markdown_window"})
_CURRENT_PDF_WINDOW_KEYS = frozenset({"start_line", "end_line", "confidence"})
_MENTIONED_STATEMENT_OLD_KEYS = frozenset(
    {
        "document_id",
        "document_title",
        "statement_index",
        "name",
        "reference_names",
        "used_by_names",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    }
)
_MENTIONED_STATEMENT_LINE_KEYS = (
    "markdown_start_line",
    "markdown_end_line",
    "proof_markdown_start_line",
    "proof_markdown_end_line",
)
_PROJECT_DOCUMENT_EVENTS = frozenset(
    {"project_document_added", "project_document_changed"}
)


def _json_type(dialect_name: str):
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_object(
    value: object,
    *,
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{context} is not an object")
    return value


def _require_exact_keys(
    value: dict[str, Any],
    expected: frozenset[str],
    *,
    context: str,
) -> None:
    if frozenset(value) != expected:
        raise RuntimeError(f"{context} does not have the exact supported keys")


def _validate_project_document_snapshot(value: object, *, context: str) -> None:
    snapshot = _require_object(value, context=context)
    _require_exact_keys(snapshot, _PROJECT_DOCUMENT_SNAPSHOT_KEYS, context=context)
    if not all(isinstance(snapshot[key], str) for key in ("id", "title", "status")):
        raise RuntimeError(f"{context} identity or status is invalid")
    if any(
        snapshot[key] is not None and not isinstance(snapshot[key], str)
        for key in _PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS
    ):
        raise RuntimeError(f"{context} digest is invalid")


def _validate_current_pdf(value: object) -> None:
    current_pdf = _require_object(value, context="stored initial current PDF")
    _require_exact_keys(
        current_pdf,
        _CURRENT_PDF_KEYS,
        context="stored initial current PDF",
    )
    if current_pdf["name"] is not None and not isinstance(current_pdf["name"], str):
        raise RuntimeError("stored initial current PDF name is invalid")
    document_id = current_pdf["document_id"]
    if document_id is not None and not isinstance(document_id, str):
        raise RuntimeError("stored initial current PDF document ID is invalid")
    page = current_pdf["page"]
    if page is None:
        return
    page = _require_object(page, context="stored initial current PDF page")
    _require_exact_keys(
        page,
        _CURRENT_PDF_PAGE_KEYS,
        context="stored initial current PDF page",
    )
    if not _is_strict_int(page["page_index"]) or page["page_index"] < 0:
        raise RuntimeError("stored initial current PDF page index is invalid")
    if document_id is None:
        raise RuntimeError("stored initial current PDF page has no document ID")
    window = page["markdown_window"]
    if window is None:
        return
    window = _require_object(
        window,
        context="stored initial current PDF markdown window",
    )
    _require_exact_keys(
        window,
        _CURRENT_PDF_WINDOW_KEYS,
        context="stored initial current PDF markdown window",
    )
    start_line = window["start_line"]
    end_line = window["end_line"]
    confidence = window["confidence"]
    if (
        not _is_strict_int(start_line)
        or not _is_strict_int(end_line)
        or start_line < 1
        or end_line < start_line
        or not isinstance(confidence, str)
        or confidence not in {"high", "medium"}
    ):
        raise RuntimeError("stored initial current PDF markdown window is invalid")


def _migrate_baseline(value: object) -> dict[str, Any]:
    baseline = _require_object(value, context="stored chat context baseline")
    _require_exact_keys(
        baseline,
        _BASELINE_V2_KEYS,
        context="stored chat context baseline",
    )
    if type(baseline["schemaVersion"]) is not int or baseline["schemaVersion"] != 2:
        raise RuntimeError("stored chat context baseline is not schema version 2")

    project_documents = _require_object(
        baseline["projectDocuments"],
        context="stored baseline project documents",
    )
    _require_exact_keys(
        project_documents,
        _PROJECT_DOCUMENTS_KEYS,
        context="stored baseline project documents",
    )
    if not _is_strict_int(project_documents["total_count"]) or not _is_strict_int(
        project_documents["rendered_count"]
    ):
        raise RuntimeError("stored baseline project document counts are invalid")
    if not isinstance(project_documents["truncated"], bool):
        raise RuntimeError("stored baseline project document truncation is invalid")
    items = project_documents["items"]
    if not isinstance(items, list):
        raise RuntimeError("stored baseline project document items are not an array")
    for index, raw_item in enumerate(items):
        item = _require_object(
            raw_item,
            context=f"stored baseline project document item {index}",
        )
        _require_exact_keys(
            item,
            _PROJECT_DOCUMENT_ITEM_KEYS,
            context=f"stored baseline project document item {index}",
        )
        if (
            not isinstance(item["id"], str)
            or not isinstance(item["title"], str)
            or not isinstance(item["status"], str)
            or item["status"] not in _MODEL_DOCUMENT_STATUSES
            or not isinstance(item["is_current"], bool)
        ):
            raise RuntimeError(
                f"stored baseline project document item {index} is invalid"
            )

    snapshots = baseline["projectDocumentSnapshots"]
    if not isinstance(snapshots, list):
        raise RuntimeError("stored baseline project snapshots are not an array")
    for index, snapshot in enumerate(snapshots):
        _validate_project_document_snapshot(
            snapshot,
            context=f"stored baseline project snapshot {index}",
        )
    _validate_current_pdf(baseline["initialCurrentPdf"])
    return {
        "schemaVersion": 3,
        "projectDocumentSnapshots": snapshots,
        "initialCurrentPdf": baseline["initialCurrentPdf"],
    }


def _migrate_project_document_metadata(value: object) -> dict[str, Any]:
    metadata = _require_object(value, context="stored project document metadata")
    _require_exact_keys(
        metadata,
        frozenset({"project_document_events"}),
        context="stored project document metadata",
    )
    raw_events = metadata["project_document_events"]
    if not isinstance(raw_events, list) or not raw_events:
        raise RuntimeError("stored project document events are not a non-empty array")
    migrated_events: list[dict[str, Any]] = []
    for index, raw_event in enumerate(raw_events):
        context = f"stored project document event {index}"
        event = _require_object(raw_event, context=context)
        _require_exact_keys(event, _PROJECT_DOCUMENT_EVENT_KEYS, context=context)
        item = _require_object(event["item"], context=f"{context} item")
        _require_exact_keys(
            item,
            _PROJECT_DOCUMENT_ITEM_KEYS,
            context=f"{context} item",
        )
        if (
            not isinstance(item["id"], str)
            or not isinstance(item["title"], str)
            or not isinstance(item["status"], str)
            or item["status"] not in _MODEL_DOCUMENT_STATUSES
            or not isinstance(item["is_current"], bool)
        ):
            raise RuntimeError(f"{context} item is invalid")
        _validate_project_document_snapshot(
            event["snapshot"],
            context=f"{context} snapshot",
        )
        migrated_events.append(
            {
                "snapshot": event["snapshot"],
                "model_status": item["status"],
            }
        )
    return {"project_document_events": migrated_events}


def _validate_old_mentioned_statement(value: object, *, index: int) -> dict[str, Any]:
    context = f"stored mentioned statement {index}"
    statement = _require_object(value, context=context)
    _require_exact_keys(statement, _MENTIONED_STATEMENT_OLD_KEYS, context=context)
    if (
        not isinstance(statement["document_id"], str)
        or not isinstance(statement["document_title"], str)
        or not _is_strict_int(statement["statement_index"])
        or not isinstance(statement["name"], str)
    ):
        raise RuntimeError(f"{context} scalar fields are invalid")
    for key in ("reference_names", "used_by_names"):
        names = statement[key]
        if not isinstance(names, list) or not all(
            isinstance(name, str) for name in names
        ):
            raise RuntimeError(f"{context} {key} is invalid")
    if any(
        statement[key] is not None and not _is_strict_int(statement[key])
        for key in _MENTIONED_STATEMENT_LINE_KEYS
    ):
        raise RuntimeError(f"{context} line fields are invalid")
    return statement


def _migrate_mentioned_statement_metadata(value: object) -> dict[str, Any]:
    metadata = _require_object(value, context="stored mentioned statement metadata")
    _require_exact_keys(
        metadata,
        frozenset({"mentioned_statements"}),
        context="stored mentioned statement metadata",
    )
    raw_statements = metadata["mentioned_statements"]
    if not isinstance(raw_statements, list) or not raw_statements:
        raise RuntimeError("stored mentioned statements are not a non-empty array")
    statements = [
        _validate_old_mentioned_statement(statement, index=index)
        for index, statement in enumerate(raw_statements)
    ]
    first = statements[0]
    document_id = first["document_id"]
    document_title = first["document_title"]
    if any(
        statement["document_id"] != document_id
        or statement["document_title"] != document_title
        for statement in statements[1:]
    ):
        raise RuntimeError("stored mentioned statements do not share one document")
    return {
        "document_id": document_id,
        "document_title": document_title,
        "mentioned_statements": [
            {
                key: value
                for key, value in statement.items()
                if key not in {"document_id", "document_title"}
            }
            for statement in statements
        ],
    }


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    threads = sa.table(
        "chat_threads",
        sa.column("id", sa.Uuid()),
        sa.column("metadata_json", json_type),
    )
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("context_event", sa.String(length=64)),
        sa.column("metadata_json", json_type),
    )

    for row in bind.execute(sa.select(threads.c.id, threads.c.metadata_json)):
        metadata = row.metadata_json
        if not isinstance(metadata, dict) or "context_baseline" not in metadata:
            continue
        try:
            baseline = _migrate_baseline(metadata["context_baseline"])
        except RuntimeError as exc:
            raise RuntimeError(f"chat thread {row.id}: {exc}") from exc
        next_metadata = dict(metadata)
        next_metadata["context_baseline"] = baseline
        bind.execute(
            threads.update()
            .where(threads.c.id == row.id)
            .values(metadata_json=next_metadata)
        )

    affected_events = (*_PROJECT_DOCUMENT_EVENTS, "mentioned_statements")
    rows = bind.execute(
        sa.select(
            messages.c.id,
            messages.c.context_event,
            messages.c.metadata_json,
        ).where(messages.c.context_event.in_(affected_events))
    )
    for row in rows:
        try:
            if row.context_event in _PROJECT_DOCUMENT_EVENTS:
                next_metadata = _migrate_project_document_metadata(row.metadata_json)
            else:
                next_metadata = _migrate_mentioned_statement_metadata(row.metadata_json)
        except RuntimeError as exc:
            raise RuntimeError(
                f"chat message {row.id} event {row.context_event!r}: {exc}"
            ) from exc
        bind.execute(
            messages.update()
            .where(messages.c.id == row.id)
            .values(metadata_json=next_metadata)
        )


def downgrade() -> None:
    raise RuntimeError(
        "0041_chat_context_snapshot_shapes is a forward-only data migration"
    )
