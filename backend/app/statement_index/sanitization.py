from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from app.db.sanitization import strip_nul_chars


# Shared production reference resolution no longer emits these audit fields.
# Keep stripping them so older artifacts and research-pipeline payloads cannot
# leak into app statement-index storage.
LEGACY_STATEMENT_AUDIT_FIELDS = frozenset(
    {
        "programmatic_references",
        "reference_audit",
    }
)
LEGACY_SUMMARY_AUDIT_FIELDS = frozenset(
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


def strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def ordered_unique_ints(values: Iterable[int]) -> list[int]:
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
        direct_index = strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return ordered_unique_ints(indices)


def _used_by_pointer_indices(raw_used_by: Any) -> list[int]:
    if not isinstance(raw_used_by, list):
        return []
    indices: list[int] = []
    for pointer in raw_used_by:
        direct_index = strict_int_or_none(pointer)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(pointer, dict):
            continue
        statement_index = strict_int_or_none(pointer.get("statement_index"))
        if statement_index is not None:
            indices.append(statement_index)
    return ordered_unique_ints(indices)


def _sanitize_statement(statement: dict[str, Any]) -> dict[str, Any]:
    sanitized_statement = {
        key: value
        for key, value in statement.items()
        if key not in LEGACY_STATEMENT_AUDIT_FIELDS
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


def _sanitize_resolved_statements_for_app(payload: Any) -> dict[str, Any]:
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
            if key not in LEGACY_SUMMARY_AUDIT_FIELDS
        }

    return app_payload


@dataclass(frozen=True, slots=True, init=False)
class AppResolvedStatements:
    payload: dict[str, Any]

    def __init__(self, *, _payload: dict[str, Any], _trusted: bool = False) -> None:
        if not _trusted:
            raise TypeError(
                "Use AppResolvedStatements.from_pipeline_payload to create app "
                "resolved statement payloads."
            )
        if not isinstance(_payload, dict):
            raise TypeError("AppResolvedStatements payload must be a dictionary.")
        object.__setattr__(self, "payload", deepcopy(_payload))

    @classmethod
    def from_pipeline_payload(cls, raw_payload: Any) -> AppResolvedStatements:
        return cls(
            _payload=_sanitize_resolved_statements_for_app(raw_payload),
            _trusted=True,
        )

    def as_dict(self) -> dict[str, Any]:
        return deepcopy(self.payload)
