from __future__ import annotations

from typing import Any, cast

from app.db.sanitization import strip_nul_chars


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


def sanitize_resolved_statements_for_app(payload: Any) -> dict[str, Any]:
    sanitized = strip_nul_chars(payload)
    if not isinstance(sanitized, dict):
        raise ValueError("Resolved statements JSON must be a dictionary.")

    app_payload = dict(cast(dict[str, Any], sanitized))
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
