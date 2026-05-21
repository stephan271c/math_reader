"""add pdf annotations and chat anchors

Revision ID: 0009_add_pdf_annotations_and_chat_anchors
Revises: 0008_drop_chat_thread_document_ids
Create Date: 2026-05-21 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0009_add_pdf_annotations_and_chat_anchors"
down_revision = "0008_drop_chat_thread_document_ids"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    json_type = _json_type(dialect_name)

    op.add_column(
        "document_artifacts",
        sa.Column("annotated_pdf", sa.LargeBinary(), nullable=True),
    )
    op.add_column(
        "document_artifacts",
        sa.Column("annotated_pdf_sha256", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "document_artifacts",
        sa.Column(
            "annotation_revision",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )
    if dialect_name != "sqlite":
        op.alter_column(
            "document_artifacts", "annotation_revision", server_default=None
        )

    op.create_table(
        "document_chat_anchors",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("message_id", sa.Uuid(), nullable=True),
        sa.Column("selected_text", sa.Text(), nullable=True),
        sa.Column("pages_json", json_type, nullable=False),
        sa.Column("source_offsets_json", json_type, nullable=True),
        sa.Column("sentence_indices_json", json_type, nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["message_id"], ["chat_messages.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["thread_id"], ["chat_threads.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_document_chat_anchors_project_document",
        "document_chat_anchors",
        ["project_id", "document_id"],
    )
    op.create_index(
        "ix_document_chat_anchors_thread_id",
        "document_chat_anchors",
        ["thread_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_chat_anchors_thread_id",
        table_name="document_chat_anchors",
    )
    op.drop_index(
        "ix_document_chat_anchors_project_document",
        table_name="document_chat_anchors",
    )
    op.drop_table("document_chat_anchors")
    op.drop_column("document_artifacts", "annotation_revision")
    op.drop_column("document_artifacts", "annotated_pdf_sha256")
    op.drop_column("document_artifacts", "annotated_pdf")
