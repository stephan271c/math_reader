"""store one stable thread anchor and index submitted-selection highlights

Revision ID: 0067_stable_thread_anchor
Revises: 0066_structured_annotations
"""

from __future__ import annotations

from datetime import UTC, datetime
import math
from uuid import uuid4

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


revision = "0067_stable_thread_anchor"
down_revision = "0066_structured_annotations"
branch_labels = None
depends_on = None


THREAD_ANCHOR_UNIQUE_INDEX = "uq_document_chat_anchors_thread_anchor"
THREAD_ANCHOR_OVERLAY_INDEX = "ix_document_chat_anchors_document_thread_anchor"
SUBMITTED_HIGHLIGHT_INDEX = "ix_document_chat_anchors_thread_document_submitted"
THREAD_ANCHOR_SELECTION_INDEX_CHECK = (
    "ck_document_chat_anchors_thread_anchor_selection_index_null"
)


def _first_rectangle_pages(
    pages: object,
    *,
    anchor_id: object,
    thread_id: object,
) -> list[dict[str, object]]:
    detail = f"thread_id={thread_id} anchor_id={anchor_id}"
    if not isinstance(pages, list) or not pages:
        raise RuntimeError(f"Cannot backfill stable chat anchor {detail}: pages_json")
    page = pages[0]
    if not isinstance(page, dict):
        raise RuntimeError(
            f"Cannot backfill stable chat anchor {detail}: pages_json[0]"
        )
    page_index = page.get("page_index")
    if type(page_index) is not int or page_index < 0:
        raise RuntimeError(
            f"Cannot backfill stable chat anchor {detail}: pages_json[0].page_index"
        )
    rects = page.get("rects")
    if not isinstance(rects, list) or not rects or not isinstance(rects[0], dict):
        raise RuntimeError(
            f"Cannot backfill stable chat anchor {detail}: pages_json[0].rects[0]"
        )
    rect = rects[0]
    coordinates: dict[str, float | int] = {}
    for key in ("x0", "y0", "x1", "y1"):
        value = rect.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(
                f"Cannot backfill stable chat anchor {detail}: "
                f"pages_json[0].rects[0].{key}"
            )
        if not math.isfinite(float(value)):
            raise RuntimeError(
                f"Cannot backfill stable chat anchor {detail}: "
                f"pages_json[0].rects[0].{key}"
            )
        coordinates[key] = value
    if coordinates["x1"] <= coordinates["x0"] or coordinates["y1"] <= coordinates["y0"]:
        raise RuntimeError(
            f"Cannot backfill stable chat anchor {detail}: rectangle area"
        )
    return [{"page_index": page_index, "rects": [coordinates]}]


def _backfill_thread_anchors() -> None:
    bind = op.get_bind()
    anchors = sa.table(
        "document_chat_anchors",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("message_id", sa.Uuid()),
        sa.column("selection_index", sa.Integer()),
        sa.column("source", sa.String()),
        sa.column("selected_text", sa.Text()),
        sa.column("pages_json", sa.JSON().with_variant(JSONB(), "postgresql")),
        sa.column("source_offsets_json", sa.JSON().with_variant(JSONB(), "postgresql")),
        sa.column(
            "sentence_indices_json", sa.JSON().with_variant(JSONB(), "postgresql")
        ),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("canonical_index", sa.Integer()),
    )
    existing = anchors.alias("existing_thread_anchor")
    candidates = bind.execute(
        sa.select(
            anchors.c.id,
            anchors.c.document_id,
            anchors.c.thread_id,
            anchors.c.selected_text,
            anchors.c.pages_json,
        )
        .join(
            messages,
            sa.and_(
                messages.c.id == anchors.c.message_id,
                messages.c.thread_id == anchors.c.thread_id,
            ),
        )
        .where(
            anchors.c.source == "submitted_selection",
            anchors.c.message_id.is_not(None),
            anchors.c.selection_index == 0,
            messages.c.role == "human",
            ~sa.exists(
                sa.select(1).where(
                    existing.c.thread_id == anchors.c.thread_id,
                    existing.c.source == "thread_anchor",
                )
            ),
        )
        .order_by(
            anchors.c.thread_id.asc(),
            messages.c.canonical_index.asc(),
            messages.c.id.asc(),
            anchors.c.id.asc(),
        )
    ).all()
    seen_threads: set[object] = set()
    now = datetime.now(UTC)
    for row in candidates:
        if row.thread_id in seen_threads:
            continue
        seen_threads.add(row.thread_id)
        pages_json = _first_rectangle_pages(
            row.pages_json,
            anchor_id=row.id,
            thread_id=row.thread_id,
        )
        bind.execute(
            anchors.insert().values(
                id=uuid4(),
                document_id=row.document_id,
                thread_id=row.thread_id,
                message_id=None,
                selection_index=None,
                source="thread_anchor",
                selected_text=(row.selected_text or "")[:80],
                pages_json=pages_json,
                source_offsets_json=None,
                sentence_indices_json=None,
                created_at=now,
                updated_at=now,
            )
        )


def upgrade() -> None:
    op.add_column(
        "chat_threads",
        sa.Column(
            "stable_anchor_initialized",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.create_check_constraint(
            THREAD_ANCHOR_SELECTION_INDEX_CHECK,
            "source != 'thread_anchor' OR selection_index IS NULL",
        )
    op.create_index(
        THREAD_ANCHOR_UNIQUE_INDEX,
        "document_chat_anchors",
        ["thread_id"],
        unique=True,
        sqlite_where=sa.text("source = 'thread_anchor'"),
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )
    op.create_index(
        THREAD_ANCHOR_OVERLAY_INDEX,
        "document_chat_anchors",
        ["document_id", "id"],
        sqlite_where=sa.text("source = 'thread_anchor'"),
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )
    op.create_index(
        SUBMITTED_HIGHLIGHT_INDEX,
        "document_chat_anchors",
        ["thread_id", "document_id", "id"],
        sqlite_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )
    _backfill_thread_anchors()
    op.execute(
        sa.text(
            "UPDATE chat_threads SET stable_anchor_initialized = true "
            "WHERE id IN ("
            "SELECT thread_id FROM document_chat_anchors "
            "WHERE source = 'thread_anchor'"
            ")"
        )
    )


def downgrade() -> None:
    op.execute(
        sa.text("DELETE FROM document_chat_anchors WHERE source = 'thread_anchor'")
    )
    op.drop_index(SUBMITTED_HIGHLIGHT_INDEX, table_name="document_chat_anchors")
    op.drop_index(THREAD_ANCHOR_OVERLAY_INDEX, table_name="document_chat_anchors")
    op.drop_index(THREAD_ANCHOR_UNIQUE_INDEX, table_name="document_chat_anchors")
    with op.batch_alter_table("document_chat_anchors") as batch_op:
        batch_op.drop_constraint(THREAD_ANCHOR_SELECTION_INDEX_CHECK, type_="check")
    op.drop_column("chat_threads", "stable_anchor_initialized")
