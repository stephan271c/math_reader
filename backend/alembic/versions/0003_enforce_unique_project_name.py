"""enforce unique project name

Revision ID: 0003_enforce_unique_project_name
Revises: 0002_drop_project_description
Create Date: 2026-04-19 00:00:00.000000
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_enforce_unique_project_name"
down_revision = "0002_drop_project_description"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Deduplicate: append suffix to duplicate names so the constraint can be added.
    op.execute(
        sa.text(
            """
            WITH dupes AS (
                SELECT id, name,
                       ROW_NUMBER() OVER (PARTITION BY name ORDER BY created_at) AS rn
                FROM projects
            )
            UPDATE projects
            SET name = dupes.name || ' (' || dupes.rn || ')'
            FROM dupes
            WHERE projects.id = dupes.id AND dupes.rn > 1
            """
        )
    )

    with op.batch_alter_table("projects") as batch_op:
        batch_op.create_unique_constraint("uq_project_name", ["name"])


def downgrade() -> None:
    with op.batch_alter_table("projects") as batch_op:
        batch_op.drop_constraint("uq_project_name", type_="unique")
