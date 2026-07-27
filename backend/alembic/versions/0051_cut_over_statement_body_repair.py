"""cut over derived statement body repair storage

Revision ID: 0051_statement_body_repair
Revises: 0050_remove_context_sidecars
"""

from __future__ import annotations

from alembic import op


revision = "0051_statement_body_repair"
down_revision = "0050_remove_context_sidecars"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The statement index and its normalized labels are application-derived
    # projections. Clear the incompatible projection before assigning the old
    # JSON column its one new meaning; ingestion's supported path rebuilds it.
    affected_documents = "SELECT DISTINCT document_id FROM document_statements"
    op.execute(
        f"DELETE FROM document_chunks WHERE document_id IN ({affected_documents})"
    )
    op.execute(
        "UPDATE document_artifacts SET rag_manifest_json = NULL "
        f"WHERE document_id IN ({affected_documents})"
    )
    op.execute(
        "UPDATE documents SET status = 'ocr_ready', processing_progress_json = NULL "
        f"WHERE id IN ({affected_documents})"
    )
    op.execute("DELETE FROM document_statement_labels")
    op.execute("DELETE FROM document_statements")

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_constraint(
            "ck_document_statements_text_origin",
            type_="check",
        )
        batch_op.alter_column(
            "fidelity_json",
            new_column_name="body_repair_json",
        )
        batch_op.create_check_constraint(
            "ck_document_statements_text_origin",
            "statement_text_origin IN ('llm', 'ocr', 'tex')",
        )


def downgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_constraint(
            "ck_document_statements_text_origin",
            type_="check",
        )
        batch_op.alter_column(
            "body_repair_json",
            new_column_name="fidelity_json",
        )
        batch_op.create_check_constraint(
            "ck_document_statements_text_origin",
            "statement_text_origin IN ('llm', 'ocr', 'tex')",
        )
