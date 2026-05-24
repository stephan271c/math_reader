"""drop redundant schema objects

Revision ID: 0017_drop_redundant_schema_objects
Revises: 0016_drop_legacy_document_artifact_fields
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

from alembic import op

revision = "0017_drop_redundant_schema_objects"
down_revision = "0016_drop_legacy_document_artifact_fields"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("project_documents") as batch_op:
        batch_op.drop_constraint("uq_project_document", type_="unique")

    op.drop_index(
        "ix_document_alignment_pages_document_page",
        table_name="document_alignment_pages",
    )
    op.drop_index(
        "ix_document_alignment_pages_document_id",
        table_name="document_alignment_pages",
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
        "ix_document_statements_document_id",
        table_name="document_statements",
    )
    op.drop_index(
        "ix_document_statement_labels_statement_id",
        table_name="document_statement_labels",
    )
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")


def downgrade() -> None:
    with op.batch_alter_table("project_documents") as batch_op:
        batch_op.create_unique_constraint(
            "uq_project_document",
            ["project_id", "document_id"],
        )

    op.create_index(
        "ix_document_alignment_pages_document_id",
        "document_alignment_pages",
        ["document_id"],
    )
    op.create_index(
        "ix_document_alignment_pages_document_page",
        "document_alignment_pages",
        ["document_id", "page_index"],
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
        "ix_document_statement_labels_statement_id",
        "document_statement_labels",
        ["document_statement_id"],
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
    )
