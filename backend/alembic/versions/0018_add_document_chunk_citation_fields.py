"""add document chunk citation fields

Revision ID: 0018_add_document_chunk_citation_fields
Revises: 0017_drop_redundant_schema_objects
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0018_add_document_chunk_citation_fields"
down_revision = "0017_drop_redundant_schema_objects"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _document_chunks_table(json_type):
    return sa.table(
        "document_chunks",
        sa.column("id", sa.Uuid()),
        sa.column("source_offsets", json_type),
        sa.column("metadata_json", json_type),
        sa.column("markdown_start_offset", sa.Integer()),
        sa.column("markdown_end_offset", sa.Integer()),
        sa.column("page_start_index", sa.Integer()),
        sa.column("page_end_index", sa.Integer()),
        sa.column("page_indices_json", json_type),
        sa.column("pdf_regions_json", json_type),
        sa.column("line_regions_json", json_type),
        sa.column("statement_indices_json", json_type),
        sa.column("math_spans_json", json_type),
        sa.column("is_oversized", sa.Boolean()),
    )


def _dict_or_empty(value):
    return value if isinstance(value, dict) else {}


def _list_or_none(value):
    return value if isinstance(value, list) else None


def _int_or_none(value):
    return value if isinstance(value, int) else None


def _list_of_dicts(value):
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _page_indices_from_regions(*region_groups):
    page_indices = set()
    for regions in region_groups:
        for region in _list_of_dicts(regions):
            page_index = region.get("page_index")
            if isinstance(page_index, int):
                page_indices.add(page_index)
    return sorted(page_indices)


def _backfill_chunk_citation_fields(bind, json_type) -> None:
    chunks = _document_chunks_table(json_type)
    rows = bind.execute(
        sa.select(
            chunks.c.id,
            chunks.c.source_offsets,
            chunks.c.metadata_json,
        )
    )
    for row in rows:
        source_offsets = _dict_or_empty(row.source_offsets)
        metadata = _dict_or_empty(row.metadata_json)
        pdf_regions = _list_or_none(metadata.get("bbox_regions"))
        line_regions = _list_or_none(metadata.get("line_regions"))
        page_indices = _page_indices_from_regions(pdf_regions, line_regions)
        values = {
            "markdown_start_offset": _int_or_none(source_offsets.get("start")),
            "markdown_end_offset": _int_or_none(source_offsets.get("end")),
            "page_start_index": page_indices[0] if page_indices else None,
            "page_end_index": page_indices[-1] if page_indices else None,
            "page_indices_json": page_indices or None,
            "pdf_regions_json": pdf_regions,
            "line_regions_json": line_regions,
            "statement_indices_json": _list_or_none(metadata.get("statement_indices")),
            "math_spans_json": _list_or_none(metadata.get("math_spans")),
            "is_oversized": metadata.get("oversized") is True,
        }
        bind.execute(chunks.update().where(chunks.c.id == row.id).values(**values))


def _backfill_chunk_metadata_json(bind, json_type) -> None:
    chunks = _document_chunks_table(json_type)
    rows = bind.execute(
        sa.select(
            chunks.c.id,
            chunks.c.pdf_regions_json,
            chunks.c.line_regions_json,
            chunks.c.statement_indices_json,
            chunks.c.math_spans_json,
            chunks.c.is_oversized,
        )
    )
    for row in rows:
        metadata = {
            "statement_indices": row.statement_indices_json or [],
            "math_spans": row.math_spans_json or [],
            "oversized": bool(row.is_oversized),
            "bbox_regions": row.pdf_regions_json or [],
            "line_regions": row.line_regions_json or [],
        }
        bind.execute(
            chunks.update().where(chunks.c.id == row.id).values(metadata_json=metadata)
        )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_chunks") as batch_op:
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
        batch_op.add_column(sa.Column("line_regions_json", json_type, nullable=True))
        batch_op.add_column(
            sa.Column("statement_indices_json", json_type, nullable=True)
        )
        batch_op.add_column(sa.Column("math_spans_json", json_type, nullable=True))
        batch_op.add_column(
            sa.Column(
                "is_oversized",
                sa.Boolean(),
                server_default=sa.false(),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column("source_ocr_markdown_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_ocr_blocks_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("source_pdf_sha256", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(
            sa.Column("chunker_version", sa.String(length=32), nullable=True)
        )
        batch_op.add_column(sa.Column("chunker_config_json", json_type, nullable=True))

    _backfill_chunk_citation_fields(bind, json_type)

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_column("metadata_json")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.add_column(sa.Column("metadata_json", json_type, nullable=True))

    _backfill_chunk_metadata_json(bind, json_type)

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_column("chunker_config_json")
        batch_op.drop_column("chunker_version")
        batch_op.drop_column("source_pdf_sha256")
        batch_op.drop_column("source_ocr_blocks_sha256")
        batch_op.drop_column("source_ocr_markdown_sha256")
        batch_op.drop_column("is_oversized")
        batch_op.drop_column("math_spans_json")
        batch_op.drop_column("statement_indices_json")
        batch_op.drop_column("line_regions_json")
        batch_op.drop_column("pdf_regions_json")
        batch_op.drop_column("page_indices_json")
        batch_op.drop_column("page_end_index")
        batch_op.drop_column("page_start_index")
        batch_op.drop_column("markdown_end_line")
        batch_op.drop_column("markdown_start_line")
        batch_op.drop_column("markdown_end_offset")
        batch_op.drop_column("markdown_start_offset")
