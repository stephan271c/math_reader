"""Canonical statement display-name construction."""

from __future__ import annotations


def statement_display_name_from_parts(
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
) -> str | None:
    """Build the app-visible name from type plus author label or system number."""

    normalized_type = _non_empty(statement_type)
    label = _non_empty(author_label) or _non_empty(system_number)
    if normalized_type and label:
        return f"{normalized_type} {label}"
    return None


def require_statement_display_name_from_parts(
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
) -> str:
    """Require the canonical name used by app-visible statement records."""

    name = statement_display_name_from_parts(
        statement_type,
        author_label,
        system_number,
    )
    if name is None:
        raise ValueError("App statement records must have a statement type and label.")
    return name


def _non_empty(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None
