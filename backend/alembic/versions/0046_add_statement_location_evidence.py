"""add statement location evidence

Revision ID: 0046_statement_location
Revises: 0045_harden_statement_identity
"""

from alembic import op
import sqlalchemy as sa


revision = "0046_statement_location"
down_revision = "0045_harden_statement_identity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("statement_location_json", sa.JSON(), nullable=True)
        )
        batch_op.add_column(sa.Column("proof_location_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("proof_location_json")
        batch_op.drop_column("statement_location_json")
