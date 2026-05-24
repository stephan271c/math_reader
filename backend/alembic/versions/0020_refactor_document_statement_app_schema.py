"""refactor document statement app schema

Revision ID: 0020_refactor_document_statement_app_schema
Revises: 0019_add_statement_proof_metadata
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from bisect import bisect_right
import re

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0020_refactor_document_statement_app_schema"
down_revision = "0019_add_statement_proof_metadata"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _document_statements_table(json_type):
    return sa.table(
        "document_statements",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("document_start_offset", sa.Integer()),
        sa.column("document_end_offset", sa.Integer()),
        sa.column("highlight_regions_json", json_type),
        sa.column("line_regions_json", json_type),
        sa.column("proof_document_start_offset", sa.Integer()),
        sa.column("proof_document_end_offset", sa.Integer()),
        sa.column("proof_highlight_regions_json", json_type),
        sa.column("proof_line_regions_json", json_type),
        sa.column("proof_source_start_offset", sa.Integer()),
        sa.column("proof_source_end_offset", sa.Integer()),
        sa.column("markdown_start_offset", sa.Integer()),
        sa.column("markdown_end_offset", sa.Integer()),
        sa.column("markdown_start_line", sa.Integer()),
        sa.column("markdown_end_line", sa.Integer()),
        sa.column("page_start_index", sa.Integer()),
        sa.column("page_end_index", sa.Integer()),
        sa.column("page_indices_json", json_type),
        sa.column("pdf_regions_json", json_type),
        sa.column("proof_markdown_start_offset", sa.Integer()),
        sa.column("proof_markdown_end_offset", sa.Integer()),
        sa.column("proof_markdown_start_line", sa.Integer()),
        sa.column("proof_markdown_end_line", sa.Integer()),
        sa.column("proof_page_start_index", sa.Integer()),
        sa.column("proof_page_end_index", sa.Integer()),
        sa.column("proof_page_indices_json", json_type),
        sa.column("proof_pdf_regions_json", json_type),
    )


def _document_artifacts_table():
    return sa.table(
        "document_artifacts",
        sa.column("document_id", sa.Uuid()),
        sa.column("ocr_markdown", sa.Text()),
    )


def _number_list(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers = []
    for item in value:
        if not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return numbers


def _normalize_region(region, *, source):
    if not isinstance(region, dict):
        return None
    page_index = region.get("page_index")
    if not isinstance(page_index, int):
        page_index = region.get("page")
    if not isinstance(page_index, int):
        return None

    bbox = _number_list(region.get("bbox_2d"))
    x0 = y0 = x1 = y1 = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox

    normalized = {
        "page_index": page_index,
        "page_number": page_index + 1,
        "bbox_2d": bbox,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "source": source,
        "confidence": region.get("confidence"),
    }
    for key in (
        "block_index",
        "global_block_index",
        "line_index",
        "global_line_index",
        "polygon",
        "text_excerpt",
        "match_mode",
        "inference_reason",
        "geometry_relation",
    ):
        if key in region:
            normalized[key] = region.get(key)
    return normalized


def _normalize_regions(regions, *, source):
    if not isinstance(regions, list):
        return []
    return [
        normalized
        for region in regions
        if (normalized := _normalize_region(region, source=source)) is not None
    ]


def _page_indices_from_regions(*region_groups):
    page_indices = set()
    for regions in region_groups:
        for region in regions:
            page_index = region.get("page_index")
            if isinstance(page_index, int):
                page_indices.add(page_index)
    return sorted(page_indices)


def _line_starts(markdown_text):
    if not isinstance(markdown_text, str):
        return None
    return [0] + [match.end() for match in re.finditer(r"\n", markdown_text)]


def _line_number_for_offset(line_starts, offset):
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(line_starts, start, end):
    if line_starts is None or not isinstance(start, int) or not isinstance(end, int):
        return None, None
    return (
        _line_number_for_offset(line_starts, start),
        _line_number_for_offset(line_starts, max(start, end - 1)),
    )


def _backfill_statement_app_fields(bind, json_type) -> None:
    statements = _document_statements_table(json_type)
    artifacts = _document_artifacts_table()
    rows = bind.execute(
        sa.select(
            statements.c.id,
            statements.c.document_start_offset,
            statements.c.document_end_offset,
            statements.c.highlight_regions_json,
            statements.c.line_regions_json,
            statements.c.proof_document_start_offset,
            statements.c.proof_document_end_offset,
            statements.c.proof_highlight_regions_json,
            statements.c.proof_line_regions_json,
            artifacts.c.ocr_markdown,
        ).select_from(
            statements.outerjoin(
                artifacts,
                statements.c.document_id == artifacts.c.document_id,
            )
        )
    )
    for row in rows:
        line_starts = _line_starts(row.ocr_markdown)
        start_line, end_line = _span_line_numbers(
            line_starts,
            row.document_start_offset,
            row.document_end_offset,
        )
        proof_start_line, proof_end_line = _span_line_numbers(
            line_starts,
            row.proof_document_start_offset,
            row.proof_document_end_offset,
        )
        pdf_regions = _normalize_regions(
            row.highlight_regions_json,
            source="statement_highlight",
        )
        line_regions = _normalize_regions(row.line_regions_json, source="alignment")
        page_indices = _page_indices_from_regions(pdf_regions, line_regions)
        proof_pdf_regions = _normalize_regions(
            row.proof_highlight_regions_json,
            source="statement_highlight",
        )
        proof_line_regions = _normalize_regions(
            row.proof_line_regions_json,
            source="alignment",
        )
        proof_page_indices = _page_indices_from_regions(
            proof_pdf_regions, proof_line_regions
        )
        bind.execute(
            statements.update()
            .where(statements.c.id == row.id)
            .values(
                markdown_start_offset=row.document_start_offset,
                markdown_end_offset=row.document_end_offset,
                markdown_start_line=start_line,
                markdown_end_line=end_line,
                page_start_index=page_indices[0] if page_indices else None,
                page_end_index=page_indices[-1] if page_indices else None,
                page_indices_json=page_indices,
                pdf_regions_json=pdf_regions,
                line_regions_json=line_regions,
                proof_markdown_start_offset=row.proof_document_start_offset,
                proof_markdown_end_offset=row.proof_document_end_offset,
                proof_markdown_start_line=proof_start_line,
                proof_markdown_end_line=proof_end_line,
                proof_page_start_index=(
                    proof_page_indices[0] if proof_page_indices else None
                ),
                proof_page_end_index=(
                    proof_page_indices[-1] if proof_page_indices else None
                ),
                proof_page_indices_json=proof_page_indices,
                proof_pdf_regions_json=proof_pdf_regions,
                proof_line_regions_json=proof_line_regions,
            )
        )


def _backfill_legacy_statement_fields(bind, json_type) -> None:
    statements = _document_statements_table(json_type)
    rows = bind.execute(
        sa.select(
            statements.c.id,
            statements.c.markdown_start_offset,
            statements.c.markdown_end_offset,
            statements.c.pdf_regions_json,
            statements.c.proof_markdown_start_offset,
            statements.c.proof_markdown_end_offset,
            statements.c.proof_pdf_regions_json,
        )
    )
    for row in rows:
        bind.execute(
            statements.update()
            .where(statements.c.id == row.id)
            .values(
                document_start_offset=row.markdown_start_offset,
                document_end_offset=row.markdown_end_offset,
                highlight_regions_json=row.pdf_regions_json,
                proof_document_start_offset=row.proof_markdown_start_offset,
                proof_document_end_offset=row.proof_markdown_end_offset,
                proof_highlight_regions_json=row.proof_pdf_regions_json,
            )
        )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("markdown_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("markdown_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("markdown_start_line", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("markdown_end_line", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("page_start_index", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("page_end_index", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("page_indices_json", json_type, nullable=True))
        batch_op.add_column(sa.Column("pdf_regions_json", json_type, nullable=True))
        batch_op.add_column(
            sa.Column("proof_markdown_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_markdown_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_markdown_start_line", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_markdown_end_line", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_page_start_index", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_page_end_index", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_page_indices_json", json_type, nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_pdf_regions_json", json_type, nullable=True)
        )

    _backfill_statement_app_fields(bind, json_type)

    op.drop_index(
        "ix_document_statements_document_offsets",
        table_name="document_statements",
    )
    op.create_index(
        "ix_document_statements_markdown_offsets",
        "document_statements",
        ["document_id", "markdown_start_offset", "markdown_end_offset"],
    )

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("part_statement_index")
        batch_op.drop_column("part_file")
        batch_op.drop_column("source_chunk")
        batch_op.drop_column("source_start_offset")
        batch_op.drop_column("source_end_offset")
        batch_op.drop_column("document_start_offset")
        batch_op.drop_column("document_end_offset")
        batch_op.drop_column("highlight_regions_json")
        batch_op.drop_column("proof_source_start_offset")
        batch_op.drop_column("proof_source_end_offset")
        batch_op.drop_column("proof_document_start_offset")
        batch_op.drop_column("proof_document_end_offset")
        batch_op.drop_column("proof_highlight_regions_json")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("part_file", sa.String(length=255), nullable=True)
        )
        batch_op.add_column(
            sa.Column("part_statement_index", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_chunk", sa.String(length=255), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(sa.Column("source_end_offset", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("document_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("document_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("highlight_regions_json", json_type, nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_source_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_source_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_document_start_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_document_end_offset", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("proof_highlight_regions_json", json_type, nullable=True)
        )

    _backfill_legacy_statement_fields(bind, json_type)

    op.drop_index(
        "ix_document_statements_markdown_offsets",
        table_name="document_statements",
    )
    op.create_index(
        "ix_document_statements_document_offsets",
        "document_statements",
        ["document_id", "document_start_offset", "document_end_offset"],
    )

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("proof_pdf_regions_json")
        batch_op.drop_column("proof_page_indices_json")
        batch_op.drop_column("proof_page_end_index")
        batch_op.drop_column("proof_page_start_index")
        batch_op.drop_column("proof_markdown_end_line")
        batch_op.drop_column("proof_markdown_start_line")
        batch_op.drop_column("proof_markdown_end_offset")
        batch_op.drop_column("proof_markdown_start_offset")
        batch_op.drop_column("pdf_regions_json")
        batch_op.drop_column("page_indices_json")
        batch_op.drop_column("page_end_index")
        batch_op.drop_column("page_start_index")
        batch_op.drop_column("markdown_end_line")
        batch_op.drop_column("markdown_start_line")
        batch_op.drop_column("markdown_end_offset")
        batch_op.drop_column("markdown_start_offset")
