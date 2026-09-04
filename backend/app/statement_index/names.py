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
    statement_type: str,
    author_label: str | None,
    system_number: str,
) -> str:
    """Format fields already canonicalized at statement admission."""

    label = author_label if author_label is not None else system_number
    return f"{statement_type} {label}"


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
