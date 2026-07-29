"""Immutable selection values shared across application boundaries."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SelectionStatementLabelInput(BaseModel):
    """Exact canonical lookup label transported through selection workflows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(strict=True)
    type: str = Field(strict=True)
    label: str = Field(strict=True)


class SelectionOffsetRange(BaseModel):
    """Nullable pair of zero-based half-open offsets for resolved source text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int | None
    end: int | None

    @field_validator("start", "end", mode="before")
    @classmethod
    def reject_coerced_offsets(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("selection offsets must be strict integers or null")
        if value < 0:
            raise ValueError("selection offsets must be non-negative")
        return value

    @model_validator(mode="after")
    def validate_offset_range(self) -> "SelectionOffsetRange":
        if self.start is None and self.end is None:
            return self
        if self.start is None or self.end is None:
            raise ValueError("selection offsets must include both start and end")
        if self.end <= self.start:
            raise ValueError("selection offsets must satisfy start < end")
        return self

    @property
    def has_known_span(self) -> bool:
        return self.start is not None and self.end is not None
