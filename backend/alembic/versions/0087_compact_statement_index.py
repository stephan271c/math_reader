"""publish the compact statement index

Revision ID: 0087_compact_statement_index
Revises: 0086_minimal_document_sources
"""

from __future__ import annotations

import json
from collections import defaultdict
import math
from typing import Any

from alembic import op
import sqlalchemy as sa

revision = "0087_compact_statement_index"
down_revision = "0086_minimal_document_sources"
branch_labels = None
depends_on = None

_ALIGNMENT_VERSION = 10
_ALIGNMENT_SHARD_VERSION = 6
_PDF_LINE_INDEX_VERSION = 2


class StatementIndexMigrationPreflightError(RuntimeError):
    """Published rows must be rebuilt instead of guessed during migration."""


def _decoded(value: object) -> object:
    return json.loads(value) if isinstance(value, str) else value


def _integer_list(value: object, *, field: str) -> list[int]:
    value = _decoded(value)
    if value is None:
        return []
    if not isinstance(value, list) or any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for item in value
    ):
        raise ValueError(f"{field} is not a list of statement indices")
    if len(value) != len(set(value)):
        raise ValueError(f"{field} contains duplicate statement indices")
    return value


def _accepted_range(
    start: object,
    end: object,
    location: object,
    *,
    source_kind: str,
    required: bool = False,
) -> tuple[int, int] | None:
    if start is None and end is None:
        accepted = None
    elif (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
        and 0 <= start < end
    ):
        accepted = (start, end)
    else:
        raise ValueError(f"{source_kind} Markdown range is incomplete or invalid")
    if required and accepted is None:
        raise ValueError(f"{source_kind} Markdown range is required")

    payload = _decoded(location)
    if payload is None:
        return accepted
    if not isinstance(payload, dict) or payload.get("schema_version") != (
        "statement-location-v5"
    ):
        raise ValueError(f"{source_kind} location evidence has an unsupported schema")
    locations = payload.get("text_locations")
    if not isinstance(locations, list):
        raise ValueError(f"{source_kind} location evidence is malformed")
    canonical: list[tuple[int, int]] = []
    for item in locations:
        if not isinstance(item, dict) or item.get("source_kind") != source_kind:
            raise ValueError(
                f"{source_kind} location evidence has inconsistent ownership"
            )
        if item.get("role") != "canonical":
            continue
        span = item.get("span")
        if not isinstance(span, dict):
            raise ValueError(f"{source_kind} canonical location is malformed")
        item_start, item_end = span.get("start_offset"), span.get("end_offset")
        if (
            not isinstance(item_start, int)
            or isinstance(item_start, bool)
            or not isinstance(item_end, int)
            or isinstance(item_end, bool)
            or not 0 <= item_start < item_end
        ):
            raise ValueError(f"{source_kind} canonical location is invalid")
        canonical.append((item_start, item_end))
    if canonical and canonical != [accepted]:
        raise ValueError(f"{source_kind} canonical candidates disagree")
    return accepted


def _range_is_alignment_covered(
    markdown: str, mappings: list[tuple[int, int]], accepted: tuple[int, int]
) -> bool:
    start, end = accepted
    if end > len(markdown):
        return False
    cursor = start
    found_geometry = False
    for map_start, map_end in sorted(mappings):
        if map_end <= cursor or map_start >= end:
            continue
        found_geometry = True
        if map_start > cursor and markdown[cursor:map_start].strip():
            return False
        cursor = max(cursor, min(end, map_end))
        if cursor >= end:
            break
    return found_geometry and (cursor >= end or not markdown[cursor:end].strip())


def _strict_nonnegative_integer(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _strict_bbox(value: object, *, field: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field} must contain four numbers")
    if not all(
        isinstance(item, int | float)
        and not isinstance(item, bool)
        and math.isfinite(float(item))
        for item in value
    ):
        raise ValueError(f"{field} must contain four finite numbers")
    bbox = tuple(float(item) for item in value)
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        raise ValueError(f"{field} has inverted coordinates")
    return bbox  # type: ignore[return-value]


def _canonical_pdf_geometry(
    payload: object,
) -> tuple[set[int], dict[int, tuple[int, tuple[float, float, float, float]]]]:
    """Freeze the runtime PDF-line ownership needed by this migration."""

    payload = _decoded(payload)
    if not isinstance(payload, dict):
        raise ValueError("canonical PDF line index is unavailable")
    pages = payload.get("pages")
    lines = payload.get("lines")
    if not isinstance(pages, list) or not isinstance(lines, list):
        raise ValueError("canonical PDF line index is malformed")
    page_indices: list[int] = []
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError("canonical PDF page metadata is malformed")
        for field in ("width", "height"):
            dimension = page.get(field)
            if not isinstance(dimension, int | float) or isinstance(dimension, bool):
                raise ValueError(f"canonical PDF page {field} must be numeric")
        page_indices.append(
            _strict_nonnegative_integer(
                page.get("page_index"), field="canonical PDF page_index"
            )
        )
    if len(page_indices) != len(set(page_indices)):
        raise ValueError("canonical PDF line index contains duplicate pages")
    page_set = set(page_indices)
    lines_by_index: dict[int, tuple[int, tuple[float, float, float, float]]] = {}
    for line in lines:
        if not isinstance(line, dict):
            raise ValueError("canonical PDF line is malformed")
        global_index = _strict_nonnegative_integer(
            line.get("global_line_index"), field="canonical global_pdf_line_index"
        )
        page_index = _strict_nonnegative_integer(
            line.get("page_index"), field="canonical line page_index"
        )
        _strict_nonnegative_integer(
            line.get("block_index"), field="canonical line block_index"
        )
        _strict_nonnegative_integer(
            line.get("line_index"), field="canonical line line_index"
        )
        if not isinstance(line.get("text"), str):
            raise ValueError("canonical PDF line text must be a string")
        if "norm" in line and not isinstance(line["norm"], str):
            raise ValueError("canonical PDF line norm must be a string")
        if page_index not in page_set:
            raise ValueError("canonical PDF line references an unknown page")
        if global_index in lines_by_index:
            raise ValueError("canonical PDF line index contains duplicate lines")
        lines_by_index[global_index] = (
            page_index,
            _strict_bbox(line.get("bbox_2d"), field="canonical PDF line bbox_2d"),
        )
    return page_set, lines_by_index


def _validated_alignment_mappings(
    payload: object,
    *,
    page_index: int,
    markdown: str,
    canonical_lines: dict[int, tuple[int, tuple[float, float, float, float]]],
) -> list[tuple[int, int]]:
    """Freeze compact shard hydration semantics without importing app code."""

    payload = _decoded(payload)
    if not isinstance(payload, dict) or set(payload) != {"version", "mappings"}:
        raise ValueError("alignment JSON has a non-canonical shape")
    if payload.get("version") != _ALIGNMENT_SHARD_VERSION:
        raise ValueError("alignment shard version is stale")
    raw_mappings = payload.get("mappings")
    if not isinstance(raw_mappings, list):
        raise ValueError("alignment mappings are malformed")
    mappings: list[tuple[int, int]] = []
    for item in raw_mappings:
        if not isinstance(item, dict) or set(item) not in (
            {"markdown_start", "markdown_end", "global_pdf_line_index"},
            {
                "markdown_start",
                "markdown_end",
                "global_pdf_line_index",
                "page_index",
                "inferred_bbox",
            },
        ):
            raise ValueError("alignment mapping has a non-canonical shape")
        start = _strict_nonnegative_integer(
            item.get("markdown_start"), field="alignment markdown_start"
        )
        end = _strict_nonnegative_integer(
            item.get("markdown_end"), field="alignment markdown_end"
        )
        if start >= end or end > len(markdown):
            raise ValueError("alignment mapping range is malformed")
        global_index = item.get("global_pdf_line_index")
        if global_index is None:
            inferred_page = _strict_nonnegative_integer(
                item.get("page_index"), field="inferred alignment page_index"
            )
            if inferred_page != page_index:
                raise ValueError("inferred alignment belongs to another page")
            _strict_bbox(item.get("inferred_bbox"), field="inferred alignment bbox")
        else:
            global_index = _strict_nonnegative_integer(
                global_index, field="alignment global_pdf_line_index"
            )
            canonical = canonical_lines.get(global_index)
            if canonical is None:
                raise ValueError("alignment references a missing canonical PDF line")
            if canonical[0] != page_index:
                raise ValueError("canonical PDF line belongs to another page")
        mappings.append((start, end))
    return mappings


def _preflight(bind: Any) -> list[dict[str, Any]]:
    statements = list(
        bind.execute(
            sa.text(
                "SELECT id, document_id, statement_index, markdown_start_offset, "
                "markdown_end_offset, proof_markdown_start_offset, "
                "proof_markdown_end_offset, proof_text, statement_location_json, "
                'proof_location_json, "references", used_by FROM document_statements '
                "ORDER BY document_id, statement_index"
            )
        ).mappings()
    )
    by_document_index = {
        (row["document_id"], row["statement_index"]): row for row in statements
    }
    accepted_by_document: dict[Any, list[tuple[int, int]]] = defaultdict(list)
    derived_incoming: dict[Any, list[int]] = defaultdict(list)
    edges: list[dict[str, Any]] = []
    invalid: set[Any] = set()

    for row in statements:
        try:
            for accepted in (
                _accepted_range(
                    row["markdown_start_offset"],
                    row["markdown_end_offset"],
                    row["statement_location_json"],
                    source_kind="statement",
                    required=True,
                ),
                _accepted_range(
                    row["proof_markdown_start_offset"],
                    row["proof_markdown_end_offset"],
                    row["proof_location_json"],
                    source_kind="proof",
                    required=row["proof_text"] is not None,
                ),
            ):
                if accepted is not None:
                    accepted_by_document[row["document_id"]].append(accepted)
            if (
                row["proof_text"] is None
                and row["proof_markdown_start_offset"] is not None
            ):
                raise ValueError("proof range exists without proof text")
            references = _integer_list(row["references"], field="references")
            for ordinal, target_index in enumerate(references):
                target = by_document_index.get((row["document_id"], target_index))
                if target is None:
                    raise ValueError("reference target does not exist in the document")
                edges.append(
                    {
                        "source_statement_id": row["id"],
                        "target_statement_id": target["id"],
                        "ordinal": ordinal,
                    }
                )
                derived_incoming[target["id"]].append(row["statement_index"])
        except (KeyError, TypeError, ValueError):
            invalid.add(row["document_id"])

    for row in statements:
        try:
            stored = _integer_list(row["used_by"], field="used_by")
            if sorted(stored) != sorted(derived_incoming.get(row["id"], [])):
                raise ValueError("used_by is not the exact inverse of references")
        except (TypeError, ValueError):
            invalid.add(row["document_id"])

    for label in bind.execute(
        sa.text(
            "SELECT l.document_id AS label_document_id, "
            "s.document_id AS statement_document_id "
            "FROM document_statement_labels AS l LEFT JOIN document_statements AS s "
            "ON s.id = l.document_statement_id"
        )
    ).mappings():
        if label["label_document_id"] != label["statement_document_id"]:
            invalid.add(label["statement_document_id"] or label["label_document_id"])

    alignment_by_document: dict[Any, list[tuple[int, int]]] = defaultdict(list)
    markdown_by_document: dict[Any, str] = {}
    pages_by_document: dict[Any, set[int]] = defaultdict(set)
    expected_pages_by_document: dict[Any, set[int]] = {}
    build_ids_by_document: dict[Any, set[Any]] = defaultdict(set)
    for row in bind.execute(
        sa.text(
            "SELECT p.document_id, p.page_index, p.alignment_version, "
            "p.pipeline_generation_id AS page_generation_id, "
            "p.ocr_revision AS page_ocr_revision, p.alignment_build_id, "
            "p.alignment_json, d.pipeline_generation_id AS document_generation_id, "
            "a.ocr_revision AS artifact_ocr_revision, a.ocr_markdown, "
            "a.pdf_line_index_json, a.pdf_line_index_version "
            "FROM document_alignment_pages AS p "
            "JOIN documents AS d ON d.id = p.document_id "
            "JOIN document_artifacts AS a ON a.document_id = p.document_id "
            "ORDER BY p.document_id, p.page_index"
        )
    ).mappings():
        try:
            markdown = row["ocr_markdown"]
            if not isinstance(markdown, str) or not markdown.strip():
                raise ValueError("OCR Markdown is unavailable")
            if row["pdf_line_index_version"] != _PDF_LINE_INDEX_VERSION:
                raise ValueError("canonical PDF line index version is stale")
            if (
                row["alignment_version"] != _ALIGNMENT_VERSION
                or row["page_generation_id"] != row["document_generation_id"]
                or row["page_ocr_revision"] != row["artifact_ocr_revision"]
            ):
                raise ValueError("alignment row is stale")
            if row["alignment_build_id"] is None:
                raise ValueError("alignment build identity is unavailable")
            expected_pages, canonical_lines = _canonical_pdf_geometry(
                row["pdf_line_index_json"]
            )
            markdown_by_document[row["document_id"]] = markdown
            expected_pages_by_document[row["document_id"]] = expected_pages
            page_index = _strict_nonnegative_integer(
                row["page_index"], field="alignment page_index"
            )
            if page_index not in expected_pages:
                raise ValueError("alignment row references an unknown PDF page")
            pages_by_document[row["document_id"]].add(page_index)
            build_ids_by_document[row["document_id"]].add(row["alignment_build_id"])
            alignment_by_document[row["document_id"]].extend(
                _validated_alignment_mappings(
                    row["alignment_json"],
                    page_index=page_index,
                    markdown=markdown,
                    canonical_lines=canonical_lines,
                )
            )
        except (KeyError, TypeError, ValueError):
            invalid.add(row["document_id"])

    for document_id, ranges in accepted_by_document.items():
        markdown = markdown_by_document.get(document_id)
        mappings = alignment_by_document.get(document_id, [])
        if (
            markdown is None
            or pages_by_document.get(document_id)
            != expected_pages_by_document.get(document_id)
            or len(build_ids_by_document.get(document_id, set())) != 1
            or any(
                not _range_is_alignment_covered(markdown, mappings, item)
                for item in ranges
            )
        ):
            invalid.add(document_id)

    if invalid:
        examples = sorted(str(item) for item in invalid)[:10]
        raise StatementIndexMigrationPreflightError(
            "Compact statement-index migration preflight failed; rebuild statement "
            "index/alignment or repair the graph before upgrading. "
            f"invalid_document_count={len(invalid)}, "
            f"example_document_ids={examples!r}."
        )
    return edges


def upgrade() -> None:
    bind = op.get_bind()
    edges = _preflight(bind)

    op.create_table(
        "document_statement_edges",
        sa.Column("source_statement_id", sa.Uuid(), nullable=False),
        sa.Column("target_statement_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "ordinal >= 0", name="ck_document_statement_edges_ordinal_nonnegative"
        ),
        sa.ForeignKeyConstraint(
            ["source_statement_id"], ["document_statements.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["target_statement_id"], ["document_statements.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("source_statement_id", "target_statement_id"),
        sa.UniqueConstraint(
            "source_statement_id",
            "ordinal",
            name="uq_document_statement_edges_source_ordinal",
        ),
    )
    op.create_index(
        "ix_document_statement_edges_target",
        "document_statement_edges",
        ["target_statement_id"],
    )
    if edges:
        edge_table = sa.table(
            "document_statement_edges",
            sa.column("source_statement_id", sa.Uuid()),
            sa.column("target_statement_id", sa.Uuid()),
            sa.column("ordinal", sa.Integer()),
        )
        op.bulk_insert(edge_table, edges)

    op.drop_index(
        "ix_document_statement_labels_lookup",
        table_name="document_statement_labels",
    )
    with op.batch_alter_table("document_statement_labels") as batch_op:
        batch_op.drop_column("document_id")
        batch_op.drop_column("created_at")
        batch_op.drop_column("updated_at")
    op.create_index(
        "ix_document_statement_labels_lookup",
        "document_statement_labels",
        ["normalized_type", "normalized_label"],
    )

    with op.batch_alter_table("document_statements") as batch_op:
        for name in (
            "ck_document_statements_text_origin",
            "ck_doc_statements_markdown_offsets",
            "ck_doc_statements_markdown_lines",
            "ck_doc_statements_page_bounds",
            "ck_doc_statements_proof_markdown_offsets",
            "ck_doc_statements_proof_markdown_lines",
            "ck_doc_statements_proof_page_bounds",
        ):
            batch_op.drop_constraint(name, type_="check")
        batch_op.create_check_constraint(
            "ck_doc_statements_markdown_offsets",
            "markdown_start_offset >= 0 AND "
            "markdown_start_offset < markdown_end_offset",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_proof_markdown_offsets",
            "((proof_text IS NULL AND proof_markdown_start_offset IS NULL AND "
            "proof_markdown_end_offset IS NULL) OR "
            "(proof_text IS NOT NULL AND proof_markdown_start_offset IS NOT NULL AND "
            "proof_markdown_end_offset IS NOT NULL AND "
            "proof_markdown_start_offset >= 0 AND "
            "proof_markdown_start_offset < proof_markdown_end_offset))",
        )
        batch_op.alter_column(
            "markdown_start_offset", existing_type=sa.Integer(), nullable=False
        )
        batch_op.alter_column(
            "markdown_end_offset", existing_type=sa.Integer(), nullable=False
        )
        for column in (
            "statement_text_origin",
            "body_repair_json",
            "markdown_start_line",
            "markdown_end_line",
            "page_start_index",
            "page_end_index",
            "page_indices_json",
            "pdf_regions_json",
            "line_regions_json",
            "statement_location_json",
            "proof_markdown_start_line",
            "proof_markdown_end_line",
            "proof_page_start_index",
            "proof_page_end_index",
            "proof_page_indices_json",
            "proof_pdf_regions_json",
            "proof_line_regions_json",
            "proof_location_json",
            "equations",
            "references",
            "used_by",
            "created_at",
            "updated_at",
        ):
            batch_op.drop_column(column)


def downgrade() -> None:
    # Discarded evidence and geometry are rebuildable and must not be invented.
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_constraint("ck_doc_statements_markdown_offsets", type_="check")
        batch_op.drop_constraint(
            "ck_doc_statements_proof_markdown_offsets", type_="check"
        )
        batch_op.alter_column(
            "markdown_start_offset", existing_type=sa.Integer(), nullable=True
        )
        batch_op.alter_column(
            "markdown_end_offset", existing_type=sa.Integer(), nullable=True
        )
        batch_op.add_column(
            sa.Column(
                "statement_text_origin",
                sa.String(length=16),
                nullable=False,
                server_default="llm",
            )
        )
        for column in (
            "body_repair_json",
            "page_indices_json",
            "pdf_regions_json",
            "line_regions_json",
            "statement_location_json",
            "proof_page_indices_json",
            "proof_pdf_regions_json",
            "proof_line_regions_json",
            "proof_location_json",
            "equations",
            "references",
            "used_by",
        ):
            batch_op.add_column(sa.Column(column, sa.JSON(), nullable=True))
        for column in (
            "markdown_start_line",
            "markdown_end_line",
            "page_start_index",
            "page_end_index",
            "proof_markdown_start_line",
            "proof_markdown_end_line",
            "proof_page_start_index",
            "proof_page_end_index",
        ):
            batch_op.add_column(sa.Column(column, sa.Integer(), nullable=True))
        for column in ("created_at", "updated_at"):
            batch_op.add_column(
                sa.Column(
                    column,
                    sa.DateTime(timezone=True),
                    nullable=False,
                    server_default=sa.func.now(),
                )
            )

    bind = op.get_bind()
    for row in bind.execute(
        sa.text(
            "SELECT s.id, s.markdown_start_offset, s.markdown_end_offset, "
            "s.proof_markdown_start_offset, s.proof_markdown_end_offset, "
            "a.ocr_markdown FROM document_statements AS s "
            "JOIN document_artifacts AS a ON a.document_id = s.document_id"
        )
    ).mappings():
        markdown = row["ocr_markdown"]
        if not isinstance(markdown, str):
            raise StatementIndexMigrationPreflightError(
                "Cannot downgrade populated compact statement rows without OCR "
                "Markdown for legacy line-bound backfill."
            )
        values: dict[str, int | None] = {}
        for prefix in ("", "proof_"):
            start = row[f"{prefix}markdown_start_offset"]
            end = row[f"{prefix}markdown_end_offset"]
            if start is None and end is None:
                values[f"{prefix}markdown_start_line"] = None
                values[f"{prefix}markdown_end_line"] = None
                continue
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or not 0 <= start < end <= len(markdown)
            ):
                raise StatementIndexMigrationPreflightError(
                    "Cannot downgrade malformed compact Markdown ranges."
                )
            values[f"{prefix}markdown_start_line"] = markdown.count("\n", 0, start) + 1
            values[f"{prefix}markdown_end_line"] = markdown.count("\n", 0, end - 1) + 1
        bind.execute(
            sa.text(
                "UPDATE document_statements SET "
                "markdown_start_line = :markdown_start_line, "
                "markdown_end_line = :markdown_end_line, "
                "proof_markdown_start_line = :proof_markdown_start_line, "
                "proof_markdown_end_line = :proof_markdown_end_line "
                "WHERE id = :statement_id"
            ),
            {**values, "statement_id": row["id"]},
        )

    # The legacy offset checks depend on the line columns populated above.
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.create_check_constraint(
            "ck_document_statements_text_origin",
            "statement_text_origin IN ('llm', 'ocr', 'tex')",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_markdown_offsets",
            "((markdown_start_offset IS NULL AND markdown_end_offset IS NULL) OR "
            "(markdown_start_offset IS NOT NULL AND markdown_end_offset IS NOT NULL "
            "AND markdown_start_offset >= 0 "
            "AND markdown_start_offset < markdown_end_offset "
            "AND markdown_start_line IS NOT NULL AND markdown_end_line IS NOT NULL))",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_markdown_lines",
            "((markdown_start_line IS NULL AND markdown_end_line IS NULL) OR "
            "(markdown_start_line IS NOT NULL AND markdown_end_line IS NOT NULL "
            "AND markdown_start_line >= 1 "
            "AND markdown_start_line <= markdown_end_line))",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_page_bounds",
            "((page_start_index IS NULL AND page_end_index IS NULL) OR "
            "(page_start_index IS NOT NULL AND page_end_index IS NOT NULL "
            "AND page_start_index >= 0 AND page_start_index <= page_end_index))",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_proof_markdown_offsets",
            "((proof_markdown_start_offset IS NULL "
            "AND proof_markdown_end_offset IS NULL) OR "
            "(proof_markdown_start_offset IS NOT NULL "
            "AND proof_markdown_end_offset IS NOT NULL "
            "AND proof_markdown_start_offset >= 0 "
            "AND proof_markdown_start_offset < proof_markdown_end_offset "
            "AND proof_markdown_start_line IS NOT NULL "
            "AND proof_markdown_end_line IS NOT NULL))",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_proof_markdown_lines",
            "((proof_markdown_start_line IS NULL "
            "AND proof_markdown_end_line IS NULL) OR "
            "(proof_markdown_start_line IS NOT NULL "
            "AND proof_markdown_end_line IS NOT NULL "
            "AND proof_markdown_start_line >= 1 "
            "AND proof_markdown_start_line <= proof_markdown_end_line))",
        )
        batch_op.create_check_constraint(
            "ck_doc_statements_proof_page_bounds",
            "((proof_page_start_index IS NULL AND proof_page_end_index IS NULL) OR "
            "(proof_page_start_index IS NOT NULL AND proof_page_end_index IS NOT NULL "
            "AND proof_page_start_index >= 0 "
            "AND proof_page_start_index <= proof_page_end_index))",
        )

    graph: dict[Any, list[int]] = defaultdict(list)
    inverse: dict[Any, list[int]] = defaultdict(list)
    for row in bind.execute(
        sa.text(
            "SELECT s.id AS source_id, s.statement_index AS source_index, "
            "t.id AS target_id, t.statement_index AS target_index "
            "FROM document_statement_edges AS e "
            "JOIN document_statements AS s ON s.id = e.source_statement_id "
            "JOIN document_statements AS t ON t.id = e.target_statement_id "
            "ORDER BY s.id, e.ordinal"
        )
    ).mappings():
        graph[row["source_id"]].append(row["target_index"])
        inverse[row["target_id"]].append(row["source_index"])
    for statement_id in set(graph) | set(inverse):
        bind.execute(
            sa.text(
                'UPDATE document_statements SET "references" = :references, '
                "used_by = :used_by WHERE id = :statement_id"
            ).bindparams(
                sa.bindparam("references", type_=sa.JSON()),
                sa.bindparam("used_by", type_=sa.JSON()),
            ),
            {
                "references": graph.get(statement_id, []),
                "used_by": inverse.get(statement_id, []),
                "statement_id": statement_id,
            },
        )
    op.drop_table("document_statement_edges")

    op.drop_index(
        "ix_document_statement_labels_lookup",
        table_name="document_statement_labels",
    )
    with op.batch_alter_table("document_statement_labels") as batch_op:
        batch_op.add_column(sa.Column("document_id", sa.Uuid(), nullable=True))
        for column in ("created_at", "updated_at"):
            batch_op.add_column(
                sa.Column(
                    column,
                    sa.DateTime(timezone=True),
                    nullable=False,
                    server_default=sa.func.now(),
                )
            )
    op.execute(
        "UPDATE document_statement_labels SET document_id = "
        "(SELECT document_id FROM document_statements WHERE id = "
        "document_statement_labels.document_statement_id)"
    )
    with op.batch_alter_table("document_statement_labels") as batch_op:
        batch_op.alter_column("document_id", existing_type=sa.Uuid(), nullable=False)
        batch_op.create_foreign_key(
            "fk_document_statement_labels_document_id_documents",
            "documents",
            ["document_id"],
            ["id"],
            ondelete="CASCADE",
        )
    op.create_index(
        "ix_document_statement_labels_lookup",
        "document_statement_labels",
        ["document_id", "normalized_type", "normalized_label"],
    )
