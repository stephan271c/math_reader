"""compact alignment mappings and own OCR revision

Revision ID: 0083_compact_alignment
Revises: 0082_compact_chat
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

from alembic import op
import sqlalchemy as sa

from doc_processing.layout.artifacts.ocr_blocks import (
    parse_external_ocr_blocks_payload,
)
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.compact_page_ownership import (
    CompactAlignmentRebuildError,
    PageMarkdownRange,
    build_total_compact_alignment_pages,
    partition_markdown_across_ocr_pages,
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
_PDF_LINE_INDEX_VERSION = 2


class AlignmentMigrationPreflightError(RuntimeError):
    """Legacy alignment must be rebuilt before this contract migration."""


def _decoded(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _strict_nonnegative_int(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} is malformed")
    return value


def _canonical_generation(value: object) -> UUID:
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("document pipeline generation is malformed") from exc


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


def _mappings_follow_page_ownership(
    pages: dict[int, dict[str, Any]],
    owned_ranges: tuple[PageMarkdownRange, ...],
) -> bool:
    """Return whether every legacy mapping stays inside its canonical page range."""

    if set(pages) != set(range(len(owned_ranges))):
        return False
    for page_index, owned in enumerate(owned_ranges):
        for mapping in pages[page_index]["mappings"]:
            if (
                mapping["markdown_start"] < owned.start
                or mapping["markdown_end"] > owned.end
            ):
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


def _artifact_only_alignment_candidate(artifact: Any) -> bool:
    revision = artifact["ocr_revision"]
    has_current_revision = (
        isinstance(revision, int) and not isinstance(revision, bool) and revision > 0
    )
    has_complete_bundle = (
        artifact["ocr_markdown"] is not None
        and artifact["ocr_blocks_json"] is not None
        and artifact["pdf_line_index_json"] is not None
        and artifact["pdf_line_index_version"] == _PDF_LINE_INDEX_VERSION
    )
    return has_current_revision or has_complete_bundle


def upgrade() -> None:
    bind = op.get_bind()
    page_rows = list(
        bind.execute(
            sa.text(
                "SELECT document_id, page_index, alignment_version, "
                "pipeline_generation_id, alignment_json "
                "FROM document_alignment_pages ORDER BY document_id, page_index"
            )
        ).mappings()
    )
    artifact_rows = list(
        bind.execute(
            sa.text(
                "SELECT d.id AS document_id, d.pipeline_generation_id, "
                "a.pdf_line_index_json, a.pdf_line_index_version, a.ocr_revision, "
                "a.ocr_markdown, a.ocr_blocks_json "
                "FROM documents AS d LEFT JOIN document_artifacts AS a "
                "ON a.document_id = d.id ORDER BY d.id"
            )
        ).mappings()
    )

    retained_ranges: dict[Any, list[tuple[int, int]]] = {}
    retained_document_ids: set[Any] = set()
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
            document_id = retained["document_id"]
            has_range = False
            for start_column, end_column in range_columns:
                start = retained[start_column]
                end = retained[end_column]
                if start is None and end is None:
                    continue
                has_range = True
                if (
                    not isinstance(start, int)
                    or isinstance(start, bool)
                    or not isinstance(end, int)
                    or isinstance(end, bool)
                ):
                    retained_ranges.setdefault(document_id, []).append((-1, -1))
                else:
                    retained_ranges.setdefault(document_id, []).append((start, end))
            if has_range:
                retained_document_ids.add(document_id)

    artifacts_by_document = {row["document_id"]: row for row in artifact_rows}
    pages_by_document: dict[Any, list[Any]] = {}
    for row in page_rows:
        pages_by_document.setdefault(row["document_id"], []).append(row)

    candidate_document_ids = set(pages_by_document) | retained_document_ids
    candidate_document_ids.update(
        row["document_id"]
        for row in artifact_rows
        if _artifact_only_alignment_candidate(row)
    )

    invalid_documents: set[Any] = set()
    staged_pages: dict[Any, tuple[UUID, int, dict[int, dict[str, Any]]]] = {}
    for document_id in candidate_document_ids:
        try:
            artifact = artifacts_by_document[document_id]
            generation = _canonical_generation(artifact["pipeline_generation_id"])
            ocr_revision = _strict_nonnegative_int(
                artifact["ocr_revision"], field="canonical OCR revision"
            )
            if artifact["pdf_line_index_version"] != _PDF_LINE_INDEX_VERSION:
                raise ValueError("canonical PDF-line index version is unavailable")
            markdown = artifact["ocr_markdown"]
            if not isinstance(markdown, str):
                raise ValueError("canonical OCR Markdown is unavailable")
            ocr_blocks = parse_external_ocr_blocks_payload(
                _decoded(artifact["ocr_blocks_json"])
            )
            line_index_payload = _decoded(artifact["pdf_line_index_json"])
            if not isinstance(line_index_payload, dict):
                raise ValueError("canonical PDF-line artifact is malformed")
            line_index = PdfLineIndex.from_payload(line_index_payload).to_payload()

            # Always build the replacement candidate first. Besides providing the
            # local repair path, this validates OCR pages, PDF pages/lines, page
            # counts, and bounded geometry even when legacy rows convert exactly.
            rebuilt = build_total_compact_alignment_pages(
                markdown=markdown,
                ocr_blocks=ocr_blocks,
                pdf_line_index=line_index,
            )
            owned_ranges = partition_markdown_across_ocr_pages(markdown, ocr_blocks)
            rebuilt_mappings = [
                mapping for page in rebuilt.values() for mapping in page["mappings"]
            ]
            required_ranges = [(0, len(markdown))] if markdown else []
            required_ranges.extend(retained_ranges.get(document_id, ()))
            if not _covers_nonblank_text(markdown, rebuilt_mappings, required_ranges):
                raise CompactAlignmentRebuildError(
                    "rebuilt alignment does not cover retained Markdown"
                )

            assert isinstance(line_index, dict)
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

            converted: dict[int, dict[str, Any]] = {}
            legacy_is_exact = bool(pages_by_document.get(document_id))
            try:
                for row in pages_by_document.get(document_id, ()):
                    page_index = _strict_nonnegative_int(
                        row["page_index"], field="legacy alignment page identity"
                    )
                    if (
                        row["alignment_version"] != 9
                        or _canonical_generation(row["pipeline_generation_id"])
                        != generation
                        or page_index in converted
                    ):
                        legacy_is_exact = False
                        break
                    converted[page_index] = _compact_page(
                        _decoded(row["alignment_json"]),
                        page_index=page_index,
                        canonical_lines=canonical_lines,
                        markdown_length=len(markdown),
                    )
            except (KeyError, TypeError, ValueError):
                legacy_is_exact = False
                converted.clear()
            if set(converted) != set(rebuilt):
                legacy_is_exact = False
            if legacy_is_exact:
                legacy_is_exact = _mappings_follow_page_ownership(
                    converted,
                    owned_ranges,
                )
            if legacy_is_exact:
                converted_mappings = [
                    mapping
                    for page in converted.values()
                    for mapping in page["mappings"]
                ]
                legacy_is_exact = _covers_nonblank_text(
                    markdown, converted_mappings, required_ranges
                )

            staged_pages[document_id] = (
                generation,
                ocr_revision,
                converted if legacy_is_exact else rebuilt,
            )
        except (KeyError, TypeError, ValueError):
            invalid_documents.add(document_id)

    # Abort before any schema or row mutation, so the old application can keep
    # serving its complete legacy artifact when canonical inputs are malformed.
    _require_all_documents_convertible(invalid_documents)

    with op.batch_alter_table("document_alignment_pages") as batch_op:
        batch_op.add_column(sa.Column("ocr_revision", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("alignment_build_id", sa.Uuid(), nullable=True))

    insert_page = sa.text(
        "INSERT INTO document_alignment_pages ("
        "document_id, page_index, alignment_version, pipeline_generation_id, "
        "alignment_json, pdf_line_count, mapped_line_count, "
        "markdown_start_offset, markdown_end_offset, markdown_start_line, "
        "markdown_end_line, confidence, ocr_revision, alignment_build_id"
        ") VALUES ("
        ":document_id, :page_index, 10, :pipeline_generation_id, :payload, 0, 0, "
        "NULL, NULL, NULL, NULL, NULL, :ocr_revision, :alignment_build_id"
        ")"
    ).bindparams(
        sa.bindparam("pipeline_generation_id", type_=sa.Uuid()),
        sa.bindparam("payload", type_=sa.JSON()),
        sa.bindparam("alignment_build_id", type_=sa.Uuid()),
    )
    for document_id, (generation, ocr_revision, pages) in staged_pages.items():
        build_id = uuid4()
        bind.execute(
            sa.text(
                "DELETE FROM document_alignment_pages WHERE document_id = :document_id"
            ),
            {"document_id": document_id},
        )
        for page_index, payload in sorted(pages.items()):
            bind.execute(
                insert_page,
                {
                    "document_id": document_id,
                    "page_index": page_index,
                    "pipeline_generation_id": generation,
                    "payload": payload,
                    "ocr_revision": ocr_revision,
                    "alignment_build_id": build_id,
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
