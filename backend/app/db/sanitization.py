from __future__ import annotations

from typing import Any


def strip_nul_chars(value: Any) -> Any:
    """Remove NUL characters from values at the database persistence boundary.

    The sanitizer preserves container shape while cleaning strings in dict keys,
    dict values, and lists; it is not a general input validator.
    """

    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [strip_nul_chars(item) for item in value]
    if isinstance(value, dict):
        return {
            strip_nul_chars(key): strip_nul_chars(item) for key, item in value.items()
        }
    return value
