"""rename statement list columns

Revision ID: 0025_rename_statement_list_columns
Revises: 0024_normalize_statement_reference_pointers
Create Date: 2026-05-25 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0025_rename_statement_list_columns"
down_revision = "0024_normalize_statement_reference_pointers"
branch_labels = None
depends_on = None


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _text_list_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.ARRAY(sa.Text())
    return sa.JSON()


def _integer_list_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.ARRAY(sa.Integer())
    return sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("equations", _text_list_type(dialect_name), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "references",
                _integer_list_type(dialect_name),
                nullable=True,
                quote=True,
            )
        )
        batch_op.add_column(
            sa.Column("used_by", _integer_list_type(dialect_name), nullable=True)
        )

    if dialect_name == "postgresql":
        op.execute(
            sa.text(
                """
                UPDATE document_statements
                SET
                    equations = CASE
                        WHEN jsonb_typeof(equations_json) = 'array'
                        THEN COALESCE(
                            ARRAY(
                                SELECT elem.value #>> '{}'
                                FROM jsonb_array_elements(equations_json) AS elem(value)
                                WHERE jsonb_typeof(elem.value) = 'string'
                            ),
                            ARRAY[]::text[]
                        )
                        ELSE NULL
                    END,
                    "references" = CASE
                        WHEN jsonb_typeof(references_json) = 'array'
                        THEN COALESCE(
                            ARRAY(
                                SELECT (elem.value #>> '{}')::integer
                                FROM jsonb_array_elements(references_json) AS elem(value)
                                WHERE jsonb_typeof(elem.value) = 'number'
                                  AND (elem.value #>> '{}') ~ '^-?[0-9]+$'
                            ),
                            ARRAY[]::integer[]
                        )
                        ELSE NULL
                    END,
                    used_by = CASE
                        WHEN jsonb_typeof(used_by_json) = 'array'
                        THEN COALESCE(
                            ARRAY(
                                SELECT (elem.value #>> '{}')::integer
                                FROM jsonb_array_elements(used_by_json) AS elem(value)
                                WHERE jsonb_typeof(elem.value) = 'number'
                                  AND (elem.value #>> '{}') ~ '^-?[0-9]+$'
                            ),
                            ARRAY[]::integer[]
                        )
                        ELSE NULL
                    END
                """
            )
        )
    else:
        op.execute(
            """
            UPDATE document_statements
            SET
                equations = equations_json,
                "references" = references_json,
                used_by = used_by_json
            """
        )

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("equations_json")
        batch_op.drop_column("references_json")
        batch_op.drop_column("used_by_json")


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    json_type = _json_type(dialect_name)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(sa.Column("equations_json", json_type, nullable=True))
        batch_op.add_column(sa.Column("references_json", json_type, nullable=True))
        batch_op.add_column(sa.Column("used_by_json", json_type, nullable=True))

    if dialect_name == "postgresql":
        op.execute(
            sa.text(
                """
                UPDATE document_statements
                SET
                    equations_json = to_jsonb(equations),
                    references_json = to_jsonb("references"),
                    used_by_json = to_jsonb(used_by)
                """
            )
        )
    else:
        op.execute(
            """
            UPDATE document_statements
            SET
                equations_json = equations,
                references_json = "references",
                used_by_json = used_by
            """
        )

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("used_by")
        batch_op.drop_column("references")
        batch_op.drop_column("equations")
