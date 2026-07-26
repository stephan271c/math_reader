"""collapse current PDF context to one canonical value

Revision ID: 0039_collapse_current_pdf_context
Revises: 0038_index_submitted_selection_chat_anchors
Create Date: 2026-07-18 00:00:00.000000
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0039_collapse_current_pdf_context"
down_revision = "0038_index_submitted_selection_chat_anchors"
branch_labels = None
depends_on = None

_LEGACY_BASELINE_KEYS = frozenset(
    {
        "schemaVersion",
        "projectDocuments",
        "projectDocumentSnapshots",
        "initialCurrentPdfName",
        "initialCurrentPdfDocumentId",
        "initialCurrentPdfPage",
    }
)
_LEGACY_UNVERSIONED_BASELINE_KEYS = _LEGACY_BASELINE_KEYS - {"schemaVersion"}
_PROJECT_DOCUMENTS_KEYS = frozenset(
    {"total_count", "rendered_count", "truncated", "items"}
)
_PROJECT_DOCUMENT_ITEM_KEYS = frozenset({"id", "title", "status", "is_current"})
_PROJECT_DOCUMENT_STATUS_VALUES = frozenset(
    {"no_ocr_markdown", "ocr_markdown_no_rag_chunks", "fully_indexed"}
)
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
_LEGACY_PAGE_REQUIRED_KEYS = frozenset({"document_id", "page_index", "page_number"})
_LEGACY_PAGE_MAPPING_KEYS = frozenset(
    {
        "markdown_start_line",
        "markdown_end_line",
        "mapping_method",
        "confidence",
    }
)
_LEGACY_PAGE_MAPPING_METHODS = frozenset({"alignment", "selection_alignment"})
_LEGACY_READING_POSITION_KEYS = frozenset({"current_pdf_name", "document_id"})
_LEGACY_READING_POSITION_METADATA_KEYS = frozenset(
    {"reading_position", "current_pdf_page"}
)


def _json_type(dialect_name: str):
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_exact_keys(
    value: dict[object, object],
    expected: frozenset[str],
    *,
    context: str,
) -> None:
    if frozenset(value) != expected:
        raise RuntimeError(f"{context} does not have the exact canonical keys")


def _validate_legacy_baseline(baseline: object) -> dict[str, Any]:
    if not isinstance(baseline, dict):
        raise RuntimeError("stored chat context baseline is not an object")
    if frozenset(baseline) == _LEGACY_UNVERSIONED_BASELINE_KEYS:
        baseline = {**baseline, "schemaVersion": 1}
    else:
        _require_exact_keys(
            baseline,
            _LEGACY_BASELINE_KEYS,
            context="stored chat context baseline",
        )
    if type(baseline["schemaVersion"]) is not int or baseline["schemaVersion"] != 1:
        raise RuntimeError("unsupported stored chat context baseline")

    project_documents = baseline["projectDocuments"]
    if not isinstance(project_documents, dict):
        raise RuntimeError("stored baseline project documents are not an object")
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
    for item in items:
        if not isinstance(item, dict):
            raise RuntimeError("stored baseline project document item is not an object")
        _require_exact_keys(
            item,
            _PROJECT_DOCUMENT_ITEM_KEYS,
            context="stored baseline project document item",
        )
        if not isinstance(item["id"], str) or not isinstance(item["title"], str):
            raise RuntimeError("stored baseline project document item is invalid")
        if (
            not isinstance(item["status"], str)
            or item["status"] not in _PROJECT_DOCUMENT_STATUS_VALUES
        ):
            raise RuntimeError("stored baseline project document status is invalid")
        if not isinstance(item["is_current"], bool):
            raise RuntimeError(
                "stored baseline project document current flag is invalid"
            )

    snapshots = baseline["projectDocumentSnapshots"]
    if not isinstance(snapshots, list):
        raise RuntimeError("stored baseline project snapshots are not an array")
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            raise RuntimeError("stored baseline project snapshot is not an object")
        _require_exact_keys(
            snapshot,
            _PROJECT_DOCUMENT_SNAPSHOT_KEYS,
            context="stored baseline project snapshot",
        )
        if not all(isinstance(snapshot[key], str) for key in ("id", "title", "status")):
            raise RuntimeError("stored baseline project snapshot is invalid")
        if any(
            snapshot[key] is not None and not isinstance(snapshot[key], str)
            for key in _PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS
        ):
            raise RuntimeError("stored baseline project snapshot digest is invalid")
    return baseline


def _new_page(raw_page: object, outer_document_id: object) -> dict[str, Any] | None:
    if raw_page is None:
        return None
    if not isinstance(raw_page, dict):
        raise RuntimeError("stored current PDF page is not an object")
    page_keys = frozenset(raw_page)
    if not (
        _LEGACY_PAGE_REQUIRED_KEYS <= page_keys
        and page_keys <= _LEGACY_PAGE_REQUIRED_KEYS | _LEGACY_PAGE_MAPPING_KEYS
    ):
        raise RuntimeError("stored current PDF page is not canonical")
    document_id = raw_page["document_id"]
    page_index = raw_page["page_index"]
    page_number = raw_page["page_number"]
    if not isinstance(document_id, str):
        raise RuntimeError("stored current PDF page has no document ID")
    if outer_document_id is not None and outer_document_id != document_id:
        raise RuntimeError("stored current PDF document IDs disagree")
    if not _is_strict_int(page_index) or page_index < 0:
        raise RuntimeError("stored current PDF page index is invalid")
    if not _is_strict_int(page_number) or page_number != page_index + 1:
        raise RuntimeError("stored current PDF page number is invalid")
    provided_mapping_keys = page_keys & _LEGACY_PAGE_MAPPING_KEYS
    if all(raw_page[key] is None for key in provided_mapping_keys):
        window = None
    elif provided_mapping_keys == _LEGACY_PAGE_MAPPING_KEYS:
        start_line = raw_page["markdown_start_line"]
        end_line = raw_page["markdown_end_line"]
        mapping_method = raw_page["mapping_method"]
        confidence = raw_page["confidence"]
        if (
            start_line is None
            and end_line is None
            and mapping_method is None
            and confidence == "unavailable"
        ):
            window = None
        elif (
            _is_strict_int(start_line)
            and _is_strict_int(end_line)
            and start_line >= 1
            and end_line >= start_line
            and mapping_method in _LEGACY_PAGE_MAPPING_METHODS
            and isinstance(confidence, str)
            and confidence in {"high", "medium"}
        ):
            window = {
                "start_line": start_line,
                "end_line": end_line,
                "confidence": confidence,
            }
        else:
            raise RuntimeError(
                "stored current PDF markdown window is partial or invalid"
            )
    else:
        raise RuntimeError("stored current PDF markdown window is partial or invalid")
    return {"page_index": page_index, "markdown_window": window}


def _new_context(
    *,
    name: object,
    document_id: object,
    page: object,
) -> dict[str, Any]:
    if name is not None and not isinstance(name, str):
        raise RuntimeError("stored current PDF name is invalid")
    if document_id is not None and not isinstance(document_id, str):
        raise RuntimeError("stored current PDF document ID is invalid")
    new_page = _new_page(page, document_id)
    if new_page is not None and document_id is None:
        assert isinstance(page, dict)
        document_id = page["document_id"]
    return {"name": name, "document_id": document_id, "page": new_page}


def _old_page(page: object, document_id: object) -> dict[str, Any] | None:
    if page is None:
        return None
    assert isinstance(page, dict)
    page_index = page["page_index"]
    window = page["markdown_window"]
    result: dict[str, Any] = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_index + 1,
    }
    if window is None:
        result.update(
            markdown_start_line=None,
            markdown_end_line=None,
            mapping_method=None,
            confidence="unavailable",
        )
    else:
        result.update(
            markdown_start_line=window["start_line"],
            markdown_end_line=window["end_line"],
            mapping_method="alignment",
            confidence=window["confidence"],
        )
    return result


def _migrate(upgrading: bool) -> None:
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
        if not isinstance(metadata, dict):
            continue
        next_metadata = dict(metadata)
        next_metadata.pop("current_pdf_state", None)
        if "context_baseline" in next_metadata:
            baseline = next_metadata["context_baseline"]
            if upgrading:
                baseline = _validate_legacy_baseline(baseline)
            elif not isinstance(baseline, dict):
                raise RuntimeError("stored chat context baseline is not an object")
            next_baseline = dict(baseline)
            if upgrading:
                next_baseline["schemaVersion"] = 2
                next_baseline["initialCurrentPdf"] = _new_context(
                    name=baseline["initialCurrentPdfName"],
                    document_id=baseline["initialCurrentPdfDocumentId"],
                    page=baseline["initialCurrentPdfPage"],
                )
                for key in (
                    "initialCurrentPdfName",
                    "initialCurrentPdfDocumentId",
                    "initialCurrentPdfPage",
                ):
                    next_baseline.pop(key, None)
            else:
                if baseline.get("schemaVersion") != 2:
                    raise RuntimeError("unsupported stored chat context baseline")
                context = baseline["initialCurrentPdf"]
                next_baseline["schemaVersion"] = 1
                next_baseline["initialCurrentPdfName"] = context["name"]
                next_baseline["initialCurrentPdfDocumentId"] = context["document_id"]
                next_baseline["initialCurrentPdfPage"] = _old_page(
                    context["page"], context["document_id"]
                )
                next_baseline.pop("initialCurrentPdf", None)
            next_metadata["context_baseline"] = next_baseline
        if next_metadata != metadata:
            bind.execute(
                threads.update()
                .where(threads.c.id == row.id)
                .values(metadata_json=next_metadata)
            )

    reading_rows = bind.execute(
        sa.select(messages.c.id, messages.c.metadata_json).where(
            messages.c.context_event == "reading_position"
        )
    )
    for row in reading_rows:
        metadata = row.metadata_json
        if not isinstance(metadata, dict):
            raise RuntimeError("stored reading-position metadata is not an object")
        if upgrading:
            _require_exact_keys(
                metadata,
                _LEGACY_READING_POSITION_METADATA_KEYS,
                context="stored reading-position metadata",
            )
            position = metadata["reading_position"]
            if not isinstance(position, dict):
                raise RuntimeError("stored reading position is invalid")
            _require_exact_keys(
                position,
                _LEGACY_READING_POSITION_KEYS,
                context="stored reading position",
            )
            current_pdf = _new_context(
                name=position["current_pdf_name"],
                document_id=position["document_id"],
                page=metadata["current_pdf_page"],
            )
            if current_pdf["document_id"] is None and current_pdf["page"] is None:
                raise RuntimeError("stored reading position identifies no document")
            next_metadata = {
                "current_pdf": current_pdf,
            }
        else:
            context = metadata["current_pdf"]
            next_metadata = {
                "reading_position": {
                    "current_pdf_name": context["name"],
                    "document_id": context["document_id"],
                },
                "current_pdf_page": _old_page(context["page"], context["document_id"]),
            }
        bind.execute(
            messages.update()
            .where(messages.c.id == row.id)
            .values(metadata_json=next_metadata)
        )


def upgrade() -> None:
    _migrate(True)


def downgrade() -> None:
    _migrate(False)
