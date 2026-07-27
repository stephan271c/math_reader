"""retain the deployed head revision after folding TeX origin into 0051

Revision ID: 0057_restore_tex_origin
Revises: 0056_chat_metadata_v2
"""

from __future__ import annotations

revision = "0057_restore_tex_origin"
down_revision = "0056_chat_metadata_v2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Compatibility no-op for databases already stamped at this deployed head.
    # The final three-origin constraint is created directly by revision 0051.
    pass


def downgrade() -> None:
    pass
