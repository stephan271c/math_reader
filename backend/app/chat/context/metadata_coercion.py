"""Strict coercion helpers for chat metadata loaded from JSON columns.

They reject Python's bool-as-int behavior so persisted numeric fields do not
silently accept flags.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from app.chat.context.types import CurrentPdfPageContext


def is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def number_from_metadata(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def optional_int_from_metadata(value: object) -> int | None:
    return value if is_strict_int(value) else None


def strict_int_list_from_metadata(value: object) -> list[int] | None:
    if not isinstance(value, list):
        return None
    if not all(is_strict_int(item) for item in value):
        return None
    return list(value)


def string_list_from_metadata(value: object) -> list[str] | None:
    if not isinstance(value, list):
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    return list(value)


def filtered_string_list_from_metadata(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def coerce_current_pdf_page_context(value: object) -> CurrentPdfPageContext | None:
    """Validate persisted current-page metadata and copy only known fields."""
    if not isinstance(value, Mapping):
        return None
    document_id = value.get("document_id")
    page_index = value.get("page_index")
    page_number = value.get("page_number")
    if (
        not isinstance(document_id, str)
        or not is_strict_int(page_index)
        or not is_strict_int(page_number)
    ):
        return None

    page: CurrentPdfPageContext = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_number,
    }
    for key in ("markdown_start_line", "markdown_end_line"):
        if key not in value:
            continue
        line = value.get(key)
        if line is not None and not is_strict_int(line):
            return None
        page[key] = line
    for key in ("mapping_method", "confidence"):
        if key not in value:
            continue
        text = value.get(key)
        if text is not None and not isinstance(text, str):
            return None
        page[key] = text
    return page
