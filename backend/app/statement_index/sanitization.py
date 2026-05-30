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


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _dedupe_ints(values: list[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        return []
    indices: list[int] = []
    for reference in raw_references:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = _strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return _dedupe_ints(indices)


def _used_by_pointer_indices(raw_used_by: Any) -> list[int]:
    if not isinstance(raw_used_by, list):
        return []
    indices: list[int] = []
    for pointer in raw_used_by:
        direct_index = _strict_int_or_none(pointer)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(pointer, dict):
            continue
        statement_index = _strict_int_or_none(pointer.get("statement_index"))
        if statement_index is not None:
            indices.append(statement_index)
    return _dedupe_ints(indices)


def _sanitize_statement(statement: dict[str, Any]) -> dict[str, Any]:
    sanitized_statement = {
        key: value
        for key, value in statement.items()
        if key not in STATEMENT_AUDIT_FIELDS
    }
    if "references" in sanitized_statement:
        sanitized_statement["references"] = _reference_pointer_indices(
            sanitized_statement["references"]
        )
    if "used_by" in sanitized_statement:
        sanitized_statement["used_by"] = _used_by_pointer_indices(
            sanitized_statement["used_by"]
        )
    return sanitized_statement


def sanitize_resolved_statements_for_app(payload: Any) -> dict[str, Any]:
    sanitized = strip_nul_chars(payload)
    if not isinstance(sanitized, dict):
        raise ValueError("Resolved statements JSON must be a dictionary.")

    app_payload = dict(cast(dict[str, Any], sanitized))
    statements = app_payload.get("statements")
    if isinstance(statements, list):
        app_payload["statements"] = [
            _sanitize_statement(statement) if isinstance(statement, dict) else statement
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
