"""normalize app region schema

Revision ID: 0026_normalize_app_region_schema
Revises: 0025_rename_statement_list_columns
Create Date: 2026-05-25 00:00:00.000000
"""

from __future__ import annotations

from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0026_normalize_app_region_schema"
down_revision = "0025_rename_statement_list_columns"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bbox_or_none(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return None
        bbox.append(float(item))
    return bbox


def _page_index_or_none(region: dict[str, Any]) -> int | None:
    page_index = _strict_int_or_none(region.get("page_index"))
    if page_index is not None and page_index >= 0:
        return page_index
    legacy_page_index = _strict_int_or_none(region.get("page"))
    if legacy_page_index is not None and legacy_page_index >= 0:
        return legacy_page_index
    return None


def _normalize_pdf_regions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    output: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        page_index = _page_index_or_none(item)
        bbox = _bbox_or_none(item.get("bbox_2d"))
        if page_index is None or bbox is None:
            continue
        output.append({"page_index": page_index, "bbox_2d": bbox})
    return output


def _normalize_line_regions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    output: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        page_index = _page_index_or_none(item)
        if page_index is None:
            continue
        bbox = _bbox_or_none(item.get("bbox_2d"))
        global_line_index = _strict_int_or_none(item.get("global_line_index"))
        block_index = _strict_int_or_none(item.get("block_index"))
        line_index = _strict_int_or_none(item.get("line_index"))
        has_block_line_key = block_index is not None and line_index is not None
        if bbox is None and global_line_index is None and not has_block_line_key:
            continue
        region: dict[str, Any] = {"page_index": page_index, "bbox_2d": bbox}
        if global_line_index is not None:
            region["global_line_index"] = global_line_index
        if block_index is not None:
            region["block_index"] = block_index
        if line_index is not None:
            region["line_index"] = line_index
        output.append(region)
    return output


def _document_statements_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "document_statements",
        sa.column("id", sa.Uuid()),
        sa.column("pdf_regions_json", json_type),
        sa.column("line_regions_json", json_type),
        sa.column("proof_pdf_regions_json", json_type),
        sa.column("proof_line_regions_json", json_type),
    )


def _document_chunks_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "document_chunks",
        sa.column("id", sa.Uuid()),
        sa.column("pdf_regions_json", json_type),
        sa.column("line_regions_json", json_type),
    )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)
    statements = _document_statements_table(json_type)
    chunks = _document_chunks_table(json_type)

    for row in bind.execute(sa.select(statements)).all():
        bind.execute(
            statements.update()
            .where(statements.c.id == row.id)
            .values(
                pdf_regions_json=_normalize_pdf_regions(row.pdf_regions_json),
                line_regions_json=_normalize_line_regions(row.line_regions_json),
                proof_pdf_regions_json=_normalize_pdf_regions(
                    row.proof_pdf_regions_json
                ),
                proof_line_regions_json=_normalize_line_regions(
                    row.proof_line_regions_json
                ),
            )
        )

    for row in bind.execute(sa.select(chunks)).all():
        bind.execute(
            chunks.update()
            .where(chunks.c.id == row.id)
            .values(
                pdf_regions_json=_normalize_pdf_regions(row.pdf_regions_json),
                line_regions_json=_normalize_line_regions(row.line_regions_json),
            )
        )


def downgrade() -> None:
    pass
