"""compact alignment mappings and own OCR revision

Revision ID: 0083_compact_alignment
Revises: 0082_compact_chat
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from alembic import op
import sqlalchemy as sa

from doc_processing.selection.compact_page_ownership import (
    CompactAlignmentRebuildError,
    build_total_compact_alignment_pages,
)

revision = "0083_compact_alignment"
down_revision = "0082_compact_chat"
branch_labels = None
depends_on = None

_OBSOLETE_COLUMNS = (
    "pdf_line_count",
    "mapped_line_count",
    "markdown_start_offset",
    "markdown_end_offset",
    "markdown_start_line",
    "markdown_end_line",
    "confidence",
)
_DIAGNOSTIC_DOCUMENT_LIMIT = 10


class AlignmentMigrationPreflightError(RuntimeError):
    """Legacy alignment must be rebuilt before this contract migration."""


def _decoded(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _compact_page(
    payload: object,
    *,
    page_index: int,
    canonical_lines: dict[int, dict[str, Any]],
    markdown_length: int,
) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("lines"), list):
        raise ValueError("legacy alignment payload is malformed")
    mappings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for line in payload["lines"]:
        if not isinstance(line, dict):
            raise ValueError("legacy alignment line is malformed")
        global_index = line.get("global_line_index")
        if not isinstance(global_index, int) or isinstance(global_index, bool):
            raise ValueError("legacy alignment line identity is malformed")
        canonical = canonical_lines.get(global_index)
        if canonical is None:
            raise ValueError("legacy alignment references a missing PDF line")
        for field in (
            "page_index",
            "block_index",
            "line_index",
            "global_line_index",
            "bbox_2d",
            "text",
        ):
            if line.get(field) != canonical.get(field):
                raise ValueError(
                    "legacy alignment line differs from canonical PDF line"
                )
        if canonical.get("page_index") != page_index:
            raise ValueError("legacy alignment line belongs to another page")
        fragments = line.get("markdown_fragments", [])
        if not isinstance(fragments, list):
            raise ValueError("legacy alignment fragments are malformed")
        for fragment in fragments:
            if not isinstance(fragment, dict):
                raise ValueError("legacy alignment fragment is malformed")
            offsets = fragment.get("markdown_offsets")
            if not isinstance(offsets, dict):
                continue
            start = offsets.get("start")
            end = offsets.get("end")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or start < 0
                or start >= end
                or end > markdown_length
            ):
                raise ValueError("legacy alignment Markdown range is malformed")
            key = (start, end, global_index)
            if key in seen:
                continue
            seen.add(key)
            mappings.append(
                {
                    "markdown_start": start,
                    "markdown_end": end,
                    "global_pdf_line_index": global_index,
                }
            )
    mappings.sort(
        key=lambda item: (
            item["markdown_start"],
            item["markdown_end"],
            item["global_pdf_line_index"],
        )
    )
    return {"version": 6, "mappings": mappings}


def _covers_nonblank_text(
    markdown: str,
    mappings: list[dict[str, Any]],
    ranges: list[tuple[int, int]],
) -> bool:
    intervals = sorted(
        (item["markdown_start"], item["markdown_end"]) for item in mappings
    )
    for range_start, range_end in ranges:
        if range_start < 0 or range_start >= range_end or range_end > len(markdown):
            return False
        cursor = range_start
        for start, end in intervals:
            if end <= cursor or start >= range_end:
                continue
            if start > cursor and markdown[cursor:start].strip():
                return False
            cursor = max(cursor, min(end, range_end))
            if cursor >= range_end:
                break
        if cursor < range_end and markdown[cursor:range_end].strip():
            return False
    return True


def _require_all_documents_convertible(invalid_documents: set[Any]) -> None:
    if not invalid_documents:
        return
    examples = sorted(str(document_id) for document_id in invalid_documents)[
        :_DIAGNOSTIC_DOCUMENT_LIMIT
    ]
    raise AlignmentMigrationPreflightError(
        "Compact alignment migration preflight failed; repair or reprocess the "
        "listed documents' canonical OCR/PDF artifacts before upgrading. "
        f"invalid_document_count={len(invalid_documents)}, "
        f"example_document_ids={examples!r}."
    )


def upgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT p.document_id, p.page_index, p.alignment_json, "
            "a.pdf_line_index_json, a.ocr_revision, a.ocr_markdown, "
            "a.ocr_blocks_json "
            "FROM document_alignment_pages AS p "
            "JOIN document_artifacts AS a ON a.document_id = p.document_id "
            "ORDER BY p.document_id, p.page_index"
        )
    ).mappings()
    rows = list(rows)
    retained_ranges: dict[Any, list[tuple[int, int]]] = {}
    for table_name, range_columns in (
        (
            "document_statements",
            (
                ("markdown_start_offset", "markdown_end_offset"),
                ("proof_markdown_start_offset", "proof_markdown_end_offset"),
            ),
        ),
        ("document_chunks", (("markdown_start_offset", "markdown_end_offset"),)),
    ):
        selected = ", ".join(column for pair in range_columns for column in pair)
        for retained in bind.execute(
            sa.text(f"SELECT document_id, {selected} FROM {table_name}")
        ).mappings():
            for start_column, end_column in range_columns:
                start = retained[start_column]
                end = retained[end_column]
                if start is None and end is None:
                    continue
                if not isinstance(start, int) or not isinstance(end, int):
                    retained_ranges.setdefault(retained["document_id"], []).append(
                        (-1, -1)
                    )
                else:
                    retained_ranges.setdefault(retained["document_id"], []).append(
                        (start, end)
                    )

    invalid_documents: set[Any] = set()
    converted: list[tuple[Any, int, dict[str, Any], int]] = []
    document_markdown: dict[Any, str] = {}
    expected_pages: dict[Any, set[int]] = {}
    rebuild_artifacts: dict[Any, tuple[str, object, object, int]] = {}
    for row in rows:
        document_id = row["document_id"]
        try:
            line_index = _decoded(row["pdf_line_index_json"])
            if not isinstance(line_index, dict) or not isinstance(
                line_index.get("lines"), list
            ):
                raise ValueError("canonical PDF-line artifact is unavailable")
            markdown = row["ocr_markdown"]
            if not isinstance(markdown, str):
                raise ValueError("canonical OCR Markdown is unavailable")
            ocr_blocks = _decoded(row["ocr_blocks_json"])
            rebuild_artifacts[document_id] = (
                markdown,
                ocr_blocks,
                line_index,
                row["ocr_revision"],
            )
            document_markdown[document_id] = markdown
            pages = line_index.get("pages")
            if not isinstance(pages, list):
                raise ValueError("canonical PDF pages are unavailable")
            expected_pages[document_id] = {
                page["page_index"]
                for page in pages
                if isinstance(page, dict)
                and isinstance(page.get("page_index"), int)
                and not isinstance(page.get("page_index"), bool)
            }
            if len(expected_pages[document_id]) != len(pages):
                raise ValueError("canonical PDF page identities are malformed")
            canonical_lines: dict[int, dict[str, Any]] = {}
            for line in line_index["lines"]:
                if not isinstance(line, dict):
                    raise ValueError("canonical PDF line is malformed")
                global_index = line.get("global_line_index")
                if (
                    not isinstance(global_index, int)
                    or isinstance(global_index, bool)
                    or global_index in canonical_lines
                ):
                    raise ValueError("canonical PDF line identity is malformed")
                canonical_lines[global_index] = line
            compact = _compact_page(
                _decoded(row["alignment_json"]),
                page_index=row["page_index"],
                canonical_lines=canonical_lines,
                markdown_length=len(markdown),
            )
            converted.append(
                (document_id, row["page_index"], compact, row["ocr_revision"])
            )
        except (KeyError, TypeError, ValueError):
            invalid_documents.add(document_id)

    rows_by_document: dict[Any, list[tuple[int, dict[str, Any]]]] = {}
    for document_id, page_index, compact, _ocr_revision in converted:
        rows_by_document.setdefault(document_id, []).append((page_index, compact))
    for document_id, pages in rows_by_document.items():
        if {page_index for page_index, _compact in pages} != expected_pages.get(
            document_id, set()
        ):
            invalid_documents.add(document_id)
            continue
        mappings = [
            mapping for _page_index, compact in pages for mapping in compact["mappings"]
        ]
        markdown = document_markdown[document_id]
        ranges = [(0, len(markdown))] if markdown else []
        ranges.extend(retained_ranges.get(document_id, ()))
        if not _covers_nonblank_text(markdown, mappings, ranges):
            invalid_documents.add(document_id)

    # A legacy payload may be incomplete even though its canonical OCR/PDF
    # artifacts are sound. Rebuild those documents coarsely and totally inside
    # this transaction instead of requiring a separate old-code deployment.
    for document_id in tuple(invalid_documents):
        try:
            markdown, ocr_blocks, line_index, ocr_revision = rebuild_artifacts[
                document_id
            ]
            rebuilt = build_total_compact_alignment_pages(
                markdown=markdown,
                ocr_blocks=ocr_blocks,
                pdf_line_index=line_index,
            )
            stored_pages = {
                row["page_index"] for row in rows if row["document_id"] == document_id
            }
            if set(rebuilt) != stored_pages:
                raise CompactAlignmentRebuildError(
                    "stored alignment page set is incomplete"
                )
            mappings = [
                mapping for page in rebuilt.values() for mapping in page["mappings"]
            ]
            ranges = [(0, len(markdown))] if markdown else []
            ranges.extend(retained_ranges.get(document_id, ()))
            if not _covers_nonblank_text(markdown, mappings, ranges):
                raise CompactAlignmentRebuildError(
                    "rebuilt alignment does not cover retained Markdown"
                )
            converted = [item for item in converted if item[0] != document_id] + [
                (document_id, page_index, payload, ocr_revision)
                for page_index, payload in sorted(rebuilt.items())
            ]
            invalid_documents.remove(document_id)
        except (KeyError, TypeError, ValueError):
            continue

    # Abort before any schema or row mutation, so the old application can keep
    # serving its complete legacy artifact when canonical inputs are malformed.
    _require_all_documents_convertible(invalid_documents)

    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.add_column(sa.Column("ocr_revision", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("alignment_build_id", sa.Uuid(), nullable=True))

    build_ids = {row["document_id"]: uuid4() for row in rows}
    for row in rows:
        bind.execute(
            sa.text(
                "UPDATE document_alignment_pages SET ocr_revision = :ocr_revision, "
                "alignment_build_id = :alignment_build_id "
                "WHERE document_id = :document_id AND page_index = :page_index"
            ).bindparams(sa.bindparam("alignment_build_id", type_=sa.Uuid())),
            {
                "ocr_revision": row["ocr_revision"],
                "alignment_build_id": build_ids[row["document_id"]],
                "document_id": row["document_id"],
                "page_index": row["page_index"],
            },
        )
    for document_id, page_index, compact, ocr_revision in converted:
        if document_id in invalid_documents:
            continue
        bind.execute(
            sa.text(
                "UPDATE document_alignment_pages "
                "SET alignment_version = 10, alignment_json = :payload, "
                "ocr_revision = :ocr_revision "
                "WHERE document_id = :document_id AND page_index = :page_index"
            ).bindparams(sa.bindparam("payload", type_=sa.JSON())),
            {
                "payload": compact,
                "ocr_revision": ocr_revision,
                "document_id": document_id,
                "page_index": page_index,
            },
        )

    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.alter_column(
            "ocr_revision", existing_type=sa.Integer(), nullable=False
        )
        batch_op.alter_column(
            "alignment_build_id", existing_type=sa.Uuid(), nullable=False
        )
        for column in _OBSOLETE_COLUMNS:
            batch_op.drop_column(column)


def downgrade() -> None:
    # Compact mappings cannot recreate copied legacy PDF-line records. Clear the
    # rebuildable cache instead of inventing duplicated geometry.
    op.execute("DELETE FROM document_alignment_pages")
    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.add_column(
            sa.Column(
                "pdf_line_count", sa.Integer(), nullable=False, server_default="0"
            )
        )
        batch_op.add_column(
            sa.Column(
                "mapped_line_count", sa.Integer(), nullable=False, server_default="0"
            )
        )
        batch_op.add_column(sa.Column("markdown_start_offset", sa.Integer()))
        batch_op.add_column(sa.Column("markdown_end_offset", sa.Integer()))
        batch_op.add_column(sa.Column("markdown_start_line", sa.Integer()))
        batch_op.add_column(sa.Column("markdown_end_line", sa.Integer()))
        batch_op.add_column(sa.Column("confidence", sa.String(length=32)))
        batch_op.drop_column("ocr_revision")
        batch_op.drop_column("alignment_build_id")
