"""admit Wikipedia to shared external-source storage

Revision ID: 0075_index_wikipedia
Revises: 0074_external_source_sync
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0075_index_wikipedia"
down_revision = "0074_external_source_sync"
branch_labels = None
depends_on = None

_TABLE_CONSTRAINTS = (
    ("external_source_documents", "ck_external_source_documents_source"),
    ("external_source_sections", "ck_external_source_sections_source"),
    ("external_source_search_chunks", "ck_external_source_chunks_source"),
)


def upgrade() -> None:
    for table_name, constraint_name in _TABLE_CONSTRAINTS:
        with op.batch_alter_table(table_name) as batch:
            batch.drop_constraint(constraint_name, type_="check")
            batch.create_check_constraint(
                constraint_name,
                "source IN ('nlab', 'stacks', 'wikipedia')",
            )


def downgrade() -> None:
    bind = op.get_bind()
    for table_name in (
        "external_source_search_chunks",
        "external_source_sections",
        "external_source_documents",
    ):
        table = sa.table(table_name, sa.column("source", sa.String()))
        bind.execute(table.delete().where(table.c.source == "wikipedia"))
    for table_name, constraint_name in reversed(_TABLE_CONSTRAINTS):
        with op.batch_alter_table(table_name) as batch:
            batch.drop_constraint(constraint_name, type_="check")
            batch.create_check_constraint(
                constraint_name,
                "source IN ('nlab', 'stacks')",
            )
