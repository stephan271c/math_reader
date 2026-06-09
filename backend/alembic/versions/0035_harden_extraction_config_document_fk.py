"""harden extraction config document ownership

Revision ID: 0035_harden_extraction_config_document_fk
Revises: 0034_add_extraction_pipeline_configs
Create Date: 2026-06-09 00:00:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

revision = "0035_harden_extraction_config_document_fk"
down_revision = "0034_add_extraction_pipeline_configs"
branch_labels = None
depends_on = None


_FK_NAME = "fk_extraction_pipeline_configs_document_id_documents"


def upgrade() -> None:
    op.execute(
        sa.text(
            """
            DELETE FROM extraction_pipeline_configs
            WHERE NOT EXISTS (
                SELECT 1
                FROM documents
                WHERE documents.id = extraction_pipeline_configs.document_id
            )
            """
        )
    )
    if _has_document_cascade_fk():
        return

    with op.batch_alter_table("extraction_pipeline_configs") as batch_op:
        batch_op.create_foreign_key(
            _FK_NAME,
            "documents",
            ["document_id"],
            ["id"],
            ondelete="CASCADE",
        )


def downgrade() -> None:
    if not _has_named_fk(_FK_NAME):
        return

    with op.batch_alter_table("extraction_pipeline_configs") as batch_op:
        batch_op.drop_constraint(_FK_NAME, type_="foreignkey")


def _has_document_cascade_fk() -> bool:
    for foreign_key in inspect(op.get_bind()).get_foreign_keys(
        "extraction_pipeline_configs"
    ):
        if (
            foreign_key.get("referred_table") == "documents"
            and foreign_key.get("constrained_columns") == ["document_id"]
            and foreign_key.get("referred_columns") == ["id"]
            and foreign_key.get("options", {}).get("ondelete") == "CASCADE"
        ):
            return True
    return False


def _has_named_fk(name: str) -> bool:
    return any(
        foreign_key.get("name") == name
        for foreign_key in inspect(op.get_bind()).get_foreign_keys(
            "extraction_pipeline_configs"
        )
    )
