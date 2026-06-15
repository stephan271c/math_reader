from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from app.db.sanitization import strip_nul_chars
from app.region_geometry import (
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)


APP_STATEMENT_FIELDS = frozenset(
    {
        "index",
        "type",
        "author_label",
        "system_number",
        "statement",
        "proof",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "page_start_index",
        "page_end_index",
        "page_indices",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_page_start_index",
        "proof_page_end_index",
        "proof_page_indices",
        "proof_pdf_regions",
        "proof_line_regions",
        "equations",
        "references",
        "used_by",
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


def _project_region_payloads(statement: dict[str, Any]) -> None:
    if "pdf_regions" in statement:
        statement["pdf_regions"] = pdf_regions_to_payload(
            normalize_pdf_regions_for_app(
                statement["pdf_regions"],
                field_name="pdf_regions",
            )
        )
    if "line_regions" in statement:
        statement["line_regions"] = line_regions_to_payload(
            normalize_line_regions_for_app(
                statement["line_regions"],
                field_name="line_regions",
            )
        )
    if "proof_pdf_regions" in statement:
        statement["proof_pdf_regions"] = pdf_regions_to_payload(
            normalize_pdf_regions_for_app(
                statement["proof_pdf_regions"],
                field_name="proof_pdf_regions",
            )
        )
    if "proof_line_regions" in statement:
        statement["proof_line_regions"] = line_regions_to_payload(
            normalize_line_regions_for_app(
                statement["proof_line_regions"],
                field_name="proof_line_regions",
            )
        )


def _sanitize_statement(statement: dict[str, Any]) -> dict[str, Any]:
    sanitized_statement = {
        key: value for key, value in statement.items() if key in APP_STATEMENT_FIELDS
    }
    _project_region_payloads(sanitized_statement)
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

    payload_dict = cast(dict[str, Any], sanitized)
    statements = payload_dict.get("statements")
    return {
        "statements": [
            _sanitize_statement(statement)
            for statement in statements
            if isinstance(statement, dict)
        ]
        if isinstance(statements, list)
        else []
    }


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
