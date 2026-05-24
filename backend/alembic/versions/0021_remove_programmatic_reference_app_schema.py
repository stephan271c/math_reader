"""remove programmatic reference app schema fields

Revision ID: 0021_remove_programmatic_reference_app_schema
Revises: 0020_refactor_document_statement_app_schema, 0020_require_chat_thread_title
Create Date: 2026-05-24 00:00:00.000000
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0021_remove_programmatic_reference_app_schema"
down_revision = (
    "0020_refactor_document_statement_app_schema",
    "0020_require_chat_thread_title",
)
branch_labels = None
depends_on = None


STATEMENT_AUDIT_FIELDS = frozenset(
    {
        "programmatic_references",
        "reference_audit",
    }
)
SUMMARY_AUDIT_FIELDS = frozenset(
    {
        "programmatic_reference_total",
        "structured_comparable_reference_total",
        "exact_match_total",
        "same_type_wrong_locator_total",
        "same_locator_wrong_type_total",
        "ambiguous_total",
        "structured_only_total",
        "programmatic_only_total",
    }
)


def _json_type(dialect_name: str):
    if dialect_name == "postgresql":
        return postgresql.JSONB()
    return sa.JSON()


def _document_artifacts_table(json_type):
    return sa.table(
        "document_artifacts",
        sa.column("document_id", sa.Uuid()),
        sa.column("resolved_statements_json", json_type),
    )


def _document_statements_table():
    return sa.table(
        "document_statements",
        sa.column("document_id", sa.Uuid()),
        sa.column("source_resolved_statements_sha256", sa.String(length=64)),
    )


def _sanitize_resolved_statements(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload

    app_payload = dict(payload)
    statements = app_payload.get("statements")
    if isinstance(statements, list):
        app_payload["statements"] = [
            {
                key: value
                for key, value in statement.items()
                if key not in STATEMENT_AUDIT_FIELDS
            }
            if isinstance(statement, dict)
            else statement
            for statement in statements
        ]

    summary = app_payload.get("summary")
    if isinstance(summary, dict):
        app_payload["summary"] = {
            key: value
            for key, value in summary.items()
            if key not in SUMMARY_AUDIT_FIELDS
        }

    return app_payload


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scrub_legacy_artifact_payloads(bind, json_type) -> None:
    artifacts = _document_artifacts_table(json_type)
    statements = _document_statements_table()
    rows = bind.execute(
        sa.select(
            artifacts.c.document_id,
            artifacts.c.resolved_statements_json,
        ).where(artifacts.c.resolved_statements_json.is_not(None))
    )
    for row in rows:
        sanitized_payload = _sanitize_resolved_statements(row.resolved_statements_json)
        source_hash = _canonical_json_sha256(sanitized_payload)
        if sanitized_payload != row.resolved_statements_json:
            bind.execute(
                artifacts.update()
                .where(artifacts.c.document_id == row.document_id)
                .values(resolved_statements_json=sanitized_payload)
            )
        bind.execute(
            statements.update()
            .where(statements.c.document_id == row.document_id)
            .values(source_resolved_statements_sha256=source_hash)
        )


def upgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    _scrub_legacy_artifact_payloads(bind, json_type)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.drop_column("programmatic_references_json")
        batch_op.drop_column("reference_audit_json")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = _json_type(bind.dialect.name)

    with op.batch_alter_table("document_statements") as batch_op:
        batch_op.add_column(
            sa.Column("programmatic_references_json", json_type, nullable=True)
        )
        batch_op.add_column(sa.Column("reference_audit_json", json_type, nullable=True))
