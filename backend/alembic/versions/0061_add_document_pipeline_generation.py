"""add durable document pipeline generation identity

Revision ID: 0061_document_pipeline_generation
Revises: 0060_native_arxiv_source_magic
"""

from __future__ import annotations

from uuid import uuid4

from alembic import op
import sqlalchemy as sa


revision = "0061_document_pipeline_generation"
down_revision = "0060_native_arxiv_source_magic"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(
            sa.Column("pipeline_generation_id", sa.Uuid(), nullable=True)
        )

    bind = op.get_bind()
    document_ids = bind.execute(sa.text("SELECT id FROM documents")).scalars()
    for document_id in document_ids:
        statement = sa.text(
            "UPDATE documents SET pipeline_generation_id = :generation_id "
            "WHERE id = :document_id"
        ).bindparams(sa.bindparam("generation_id", type_=sa.Uuid()))
        bind.execute(
            statement,
            {"generation_id": uuid4(), "document_id": document_id},
        )

    with op.batch_alter_table("documents") as batch_op:
        batch_op.alter_column(
            "pipeline_generation_id",
            existing_type=sa.Uuid(),
            nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("pipeline_generation_id")
