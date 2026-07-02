"""Small parsers for correlation fields accepted at external boundaries."""

from __future__ import annotations

from uuid import UUID


def parse_optional_uuid_boundary(value: object | None, field_name: str) -> UUID | None:
    """Parse optional UUID inputs strictly enough for correlation identifiers."""

    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid {field_name} UUID: {value!r}.")
    stripped_value = value.strip()
    if stripped_value == "":
        raise ValueError(f"Invalid {field_name} UUID: {value!r}.")
    try:
        return UUID(stripped_value)
    except (TypeError, ValueError, AttributeError):
        raise ValueError(f"Invalid {field_name} UUID: {value!r}.") from None
