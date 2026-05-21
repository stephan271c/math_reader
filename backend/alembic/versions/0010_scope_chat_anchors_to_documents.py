"""scope chat anchors to documents

Revision ID: 0010_scope_chat_anchors_to_documents
Revises: 0009_add_pdf_annotations_and_chat_anchors
Create Date: 2026-05-21 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0010_scope_chat_anchors_to_documents"
down_revision = "0009_add_pdf_annotations_and_chat_anchors"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.drop_index("ix_document_chat_anchors_project_document")
        batch_op.drop_column("project_id")

    op.create_index(
        "ix_document_chat_anchors_document_id",
        "document_chat_anchors",
        ["document_id"],
    )


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    op.drop_index(
        "ix_document_chat_anchors_document_id",
        table_name="document_chat_anchors",
    )

    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.add_column(sa.Column("project_id", sa.Uuid(), nullable=True))

    if dialect_name == "postgresql":
        op.execute(
            """
            UPDATE document_chat_anchors
            SET project_id = chat_threads.project_id
            FROM chat_threads
            WHERE document_chat_anchors.thread_id = chat_threads.id
            """
        )
    else:
        op.execute(
            """
            UPDATE document_chat_anchors
            SET project_id = (
                SELECT chat_threads.project_id
                FROM chat_threads
                WHERE chat_threads.id = document_chat_anchors.thread_id
            )
            """
        )

    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.alter_column(
            "project_id",
            existing_type=sa.Uuid(),
            nullable=False,
        )
        batch_op.create_foreign_key(
            "fk_document_chat_anchors_project_id_projects",
            "projects",
            ["project_id"],
            ["id"],
            ondelete="CASCADE",
        )

    op.create_index(
        "ix_document_chat_anchors_project_document",
        "document_chat_anchors",
        ["project_id", "document_id"],
    )
