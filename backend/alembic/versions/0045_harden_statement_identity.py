"""harden persisted statement identity and location invariants

Revision ID: 0045_harden_statement_identity
Revises: 0044_add_pdf_line_index_artifact
"""

from alembic import op
import sqlalchemy as sa


revision = "0045_harden_statement_identity"
down_revision = "0044_add_pdf_line_index_artifact"
branch_labels = None
depends_on = None


_STATEMENT_TYPE_CHECK = "length(trim(statement_type)) > 0"
_SYSTEM_NUMBER_CHECK = "length(trim(system_number)) > 0"
_LOCATION_CHECKS = {
    "ck_doc_statements_markdown_offsets": """
        ((markdown_start_offset IS NULL AND markdown_end_offset IS NULL) OR
         (markdown_start_offset IS NOT NULL AND markdown_end_offset IS NOT NULL
          AND markdown_start_offset >= 0
          AND markdown_start_offset < markdown_end_offset
          AND markdown_start_line IS NOT NULL AND markdown_end_line IS NOT NULL))
    """,
    "ck_doc_statements_markdown_lines": """
        ((markdown_start_line IS NULL AND markdown_end_line IS NULL) OR
         (markdown_start_line IS NOT NULL AND markdown_end_line IS NOT NULL
          AND markdown_start_line >= 1
          AND markdown_start_line <= markdown_end_line))
    """,
    "ck_doc_statements_page_bounds": """
        ((page_start_index IS NULL AND page_end_index IS NULL) OR
         (page_start_index IS NOT NULL AND page_end_index IS NOT NULL
          AND page_start_index >= 0 AND page_start_index <= page_end_index))
    """,
    "ck_doc_statements_proof_markdown_offsets": """
        ((proof_markdown_start_offset IS NULL AND proof_markdown_end_offset IS NULL) OR
         (proof_markdown_start_offset IS NOT NULL
          AND proof_markdown_end_offset IS NOT NULL
          AND proof_markdown_start_offset >= 0
          AND proof_markdown_start_offset < proof_markdown_end_offset
          AND proof_markdown_start_line IS NOT NULL
          AND proof_markdown_end_line IS NOT NULL))
    """,
    "ck_doc_statements_proof_markdown_lines": """
        ((proof_markdown_start_line IS NULL AND proof_markdown_end_line IS NULL) OR
         (proof_markdown_start_line IS NOT NULL AND proof_markdown_end_line IS NOT NULL
          AND proof_markdown_start_line >= 1
          AND proof_markdown_start_line <= proof_markdown_end_line))
    """,
    "ck_doc_statements_proof_page_bounds": """
        ((proof_page_start_index IS NULL AND proof_page_end_index IS NULL) OR
         (proof_page_start_index IS NOT NULL AND proof_page_end_index IS NOT NULL
          AND proof_page_start_index >= 0
          AND proof_page_start_index <= proof_page_end_index))
    """,
}


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(
        sa.text(
            """
            UPDATE document_statements
            SET statement_type = (
                SELECT normalized_type
                FROM document_statement_labels
                WHERE document_statement_id = document_statements.id
                  AND length(trim(normalized_type)) > 0
                ORDER BY label_kind, normalized_type, normalized_label
                LIMIT 1
            )
            WHERE statement_type IS NULL OR length(trim(statement_type)) = 0
            """
        )
    )
    bind.execute(
        sa.text(
            """
            UPDATE document_statements
            SET statement_type = trim(statement_type)
            WHERE statement_type IS NOT NULL
            """
        )
    )
    bind.execute(
        sa.text(
            """
            UPDATE document_statements
            SET statement_type = 'Statement'
            WHERE statement_type IS NULL OR length(trim(statement_type)) = 0
            """
        )
    )
    bind.execute(
        sa.text(
            """
            UPDATE document_statements
            SET system_number = CAST(statement_index + 1 AS VARCHAR)
            WHERE system_number IS NULL OR length(trim(system_number)) = 0
            """
        )
    )
    bind.execute(
        sa.text(
            """
            UPDATE document_statements
            SET system_number = trim(system_number)
            WHERE system_number IS NOT NULL
            """
        )
    )
    invalid_identity_count = bind.execute(
        sa.text(
            """
            SELECT count(*)
            FROM document_statements
            WHERE statement_type IS NULL
               OR length(trim(statement_type)) = 0
               OR system_number IS NULL
               OR length(trim(system_number)) = 0
            """
        )
    ).scalar_one()
    if invalid_identity_count:
        raise RuntimeError(
            "Cannot harden document statement identity while rows lack a recoverable "
            f"identity; invalid_rows={invalid_identity_count}."
        )

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.alter_column(
            "statement_type",
            existing_type=sa.String(length=64),
            nullable=False,
        )
        batch_op.alter_column(
            "system_number",
            existing_type=sa.String(length=255),
            nullable=False,
        )
        batch_op.create_check_constraint(
            "ck_document_statements_statement_type_nonempty",
            _STATEMENT_TYPE_CHECK,
        )
        batch_op.create_check_constraint(
            "ck_document_statements_system_number_nonempty",
            _SYSTEM_NUMBER_CHECK,
        )
        for constraint_name, condition in _LOCATION_CHECKS.items():
            batch_op.create_check_constraint(constraint_name, condition)


def downgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        for constraint_name in reversed(_LOCATION_CHECKS):
            batch_op.drop_constraint(constraint_name, type_="check")
        batch_op.drop_constraint(
            "ck_document_statements_system_number_nonempty",
            type_="check",
        )
        batch_op.drop_constraint(
            "ck_document_statements_statement_type_nonempty",
            type_="check",
        )
        batch_op.alter_column(
            "system_number",
            existing_type=sa.String(length=255),
            nullable=True,
        )
        batch_op.alter_column(
            "statement_type",
            existing_type=sa.String(length=64),
            nullable=True,
        )
