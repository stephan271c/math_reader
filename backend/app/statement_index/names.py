"""Canonical statement display-name construction."""

from __future__ import annotations

from typing import Final


STATEMENT_TYPE_MAX_CHARS: Final = 64
STATEMENT_LABEL_MAX_CHARS: Final = 255
STATEMENT_DISPLAY_NAME_MAX_CHARS: Final = (
    STATEMENT_TYPE_MAX_CHARS + 1 + STATEMENT_LABEL_MAX_CHARS
)


def canonical_statement_type(value: str | None) -> str | None:
    """Return the bounded presentation form stored for a statement type."""

    return _canonical_display_component(value, max_chars=STATEMENT_TYPE_MAX_CHARS)


def canonical_statement_label(value: str | None) -> str | None:
    """Return the bounded presentation form stored for an author/system label."""

    return _canonical_display_component(value, max_chars=STATEMENT_LABEL_MAX_CHARS)


def statement_display_name_from_parts(
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
) -> str | None:
    """Build the app-visible name from type plus author label or system number."""

    normalized_type = canonical_statement_type(statement_type)
    label = canonical_statement_label(author_label) or canonical_statement_label(
        system_number
    )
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


def _canonical_display_component(
    value: str | None,
    *,
    max_chars: int,
) -> str | None:
    if not isinstance(value, str):
        return None
    bounded = value[:max_chars]
    normalized = bounded.strip()
    return normalized or None
