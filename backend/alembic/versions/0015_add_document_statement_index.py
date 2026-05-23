"""add document statement index

Revision ID: 0015_add_document_statement_index
Revises: 0014_add_artifact_source_hashes
Create Date: 2026-05-23 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0015_add_document_statement_index"
down_revision = "0014_add_artifact_source_hashes"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    op.create_table(
        "document_statements",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("statement_index", sa.Integer(), nullable=False),
        sa.Column("part_file", sa.String(length=255), nullable=True),
        sa.Column("part_statement_index", sa.Integer(), nullable=True),
        sa.Column("statement_type", sa.String(length=64), nullable=True),
        sa.Column("author_label", sa.String(length=255), nullable=True),
        sa.Column("system_number", sa.String(length=255), nullable=True),
        sa.Column("statement_text", sa.Text(), nullable=False),
        sa.Column("proof_text", sa.Text(), nullable=True),
        sa.Column("source_chunk", sa.String(length=255), nullable=True),
        sa.Column("source_start_offset", sa.Integer(), nullable=True),
        sa.Column("source_end_offset", sa.Integer(), nullable=True),
        sa.Column("document_start_offset", sa.Integer(), nullable=True),
        sa.Column("document_end_offset", sa.Integer(), nullable=True),
        sa.Column("highlight_regions_json", json_type, nullable=True),
        sa.Column("line_regions_json", json_type, nullable=True),
        sa.Column("equations_json", json_type, nullable=True),
        sa.Column("references_json", json_type, nullable=True),
        sa.Column("used_by_json", json_type, nullable=True),
        sa.Column("programmatic_references_json", json_type, nullable=True),
        sa.Column("reference_audit_json", json_type, nullable=True),
        sa.Column(
            "source_resolved_statements_sha256",
            sa.String(length=64),
            nullable=True,
        ),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "statement_index",
            name="uq_document_statements_document_statement_index",
        ),
    )
    op.create_index(
        "ix_document_statements_document_id",
        "document_statements",
        ["document_id"],
    )
    op.create_index(
        "ix_document_statements_document_statement_index",
        "document_statements",
        ["document_id", "statement_index"],
    )
    op.create_index(
        "ix_document_statements_author_label",
        "document_statements",
        ["document_id", "statement_type", "author_label"],
    )
    op.create_index(
        "ix_document_statements_system_number",
        "document_statements",
        ["document_id", "statement_type", "system_number"],
    )
    op.create_index(
        "ix_document_statements_document_offsets",
        "document_statements",
        ["document_id", "document_start_offset", "document_end_offset"],
    )

    op.create_table(
        "document_statement_labels",
        sa.Column("document_statement_id", sa.Uuid(), nullable=False),
        sa.Column("label_kind", sa.String(length=32), nullable=False),
        sa.Column("normalized_type", sa.String(length=64), nullable=False),
        sa.Column("normalized_label", sa.String(length=255), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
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
            ["document_statement_id"],
            ["document_statements.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "document_statement_id",
            "label_kind",
            "normalized_type",
            "normalized_label",
        ),
    )
    op.create_index(
        "ix_document_statement_labels_lookup",
        "document_statement_labels",
        ["document_id", "normalized_type", "normalized_label"],
    )
    op.create_index(
        "ix_document_statement_labels_statement_id",
        "document_statement_labels",
        ["document_statement_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_statement_labels_statement_id",
        table_name="document_statement_labels",
    )
    op.drop_index(
        "ix_document_statement_labels_lookup",
        table_name="document_statement_labels",
    )
    op.drop_table("document_statement_labels")

    op.drop_index(
        "ix_document_statements_document_offsets",
        table_name="document_statements",
    )
    op.drop_index(
        "ix_document_statements_system_number",
        table_name="document_statements",
    )
    op.drop_index(
        "ix_document_statements_author_label",
        table_name="document_statements",
    )
    op.drop_index(
        "ix_document_statements_document_statement_index",
        table_name="document_statements",
    )
    op.drop_index(
        "ix_document_statements_document_id", table_name="document_statements"
    )
    op.drop_table("document_statements")
