"""Strict coercion helpers for chat metadata loaded from JSON columns.

They reject Python's bool-as-int behavior so persisted numeric fields do not
silently accept flags.
"""

from __future__ import annotations

from typing import TypeGuard


def is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def optional_int_from_metadata(value: object) -> int | None:
    return value if is_strict_int(value) else None


def filtered_string_list_from_metadata(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]
