from __future__ import annotations

from typing import Any

from app.statement_index.schemas import StatementIndexRecord


def statement_display_name(statement: StatementIndexRecord) -> str:
    label = statement.author_label or statement.system_number
    if statement.statement_type and label:
        return f"{statement.statement_type} {label}"
    if statement.statement_type:
        return f"{statement.statement_type} {statement.statement_index}"
    return f"Statement {statement.statement_index}"


def statement_context(
    statement: StatementIndexRecord,
    *,
    matched_parts: list[str] | None = None,
    coverage: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "statement_index": statement.statement_index,
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "labels": statement.labels,
        "references": statement.references,
        "used_by": statement.used_by,
    }
    if matched_parts is not None:
        payload["matched_parts"] = matched_parts
    if coverage is not None:
        payload["coverage"] = round(coverage, 4)
    return payload
