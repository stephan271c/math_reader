"""normalize statement reference pointers

Revision ID: 0024_normalize_statement_reference_pointers
Revises: 0023_normalize_chat_generated_context_metadata
Create Date: 2026-05-25 00:00:00.000000
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0024_normalize_statement_reference_pointers"
down_revision = "0023_normalize_chat_generated_context_metadata"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _document_statements_table(json_type: sa.types.TypeEngine[Any]):
    return sa.table(
        "document_statements",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("statement_index", sa.Integer()),
        sa.column("references_json", json_type),
        sa.column("used_by_json", json_type),
    )


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _dedupe_ints(values: list[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        return []
    indices: list[int] = []
    for reference in raw_references:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = _strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return _dedupe_ints(indices)


def _used_by_pointer_indices(raw_used_by: Any) -> list[int]:
    if not isinstance(raw_used_by, list):
        return []
    indices: list[int] = []
    for reference in raw_used_by:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        source_index = _strict_int_or_none(reference.get("statement_index"))
        if source_index is not None:
            indices.append(source_index)
    return _dedupe_ints(indices)


def upgrade() -> None:
    bind = op.get_bind()
    statements = _document_statements_table(_json_type(bind.dialect.name))
    rows = bind.execute(
        sa.select(
            statements.c.id,
            statements.c.document_id,
            statements.c.statement_index,
            statements.c.references_json,
            statements.c.used_by_json,
        )
    ).all()

    rows_by_document: dict[Any, list[Any]] = defaultdict(list)
    for row in rows:
        rows_by_document[row.document_id].append(row)

    for document_rows in rows_by_document.values():
        known_indices = {row.statement_index for row in document_rows}
        references_by_id = {
            row.id: [
                target_index
                for target_index in _reference_pointer_indices(row.references_json)
                if target_index in known_indices
            ]
            for row in document_rows
        }
        used_by_by_id = {
            row.id: [
                source_index
                for source_index in _used_by_pointer_indices(row.used_by_json)
                if source_index in known_indices
            ]
            for row in document_rows
        }
        row_by_index = {row.statement_index: row for row in document_rows}

        for source in document_rows:
            for target_index in references_by_id[source.id]:
                target = row_by_index[target_index]
                used_by_by_id[target.id] = _dedupe_ints(
                    [*used_by_by_id[target.id], source.statement_index]
                )

        for row in document_rows:
            bind.execute(
                statements.update()
                .where(statements.c.id == row.id)
                .values(
                    references_json=references_by_id[row.id],
                    used_by_json=used_by_by_id[row.id],
                )
            )


def downgrade() -> None:
    pass
