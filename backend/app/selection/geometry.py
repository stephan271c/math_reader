"""Strict app-facing PDF selection geometry models."""

from __future__ import annotations

from math import isfinite
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class StrictSelectionRect(BaseModel):
    """Client selection rectangle with finite, positive-area PDF coordinates."""

    model_config = ConfigDict(extra="forbid")

    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1", mode="before")
    @classmethod
    def reject_bool_and_non_numeric(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("selection coordinates must be numeric")
        return value

    @model_validator(mode="after")
    def validate_area(self) -> Self:
        if not all(isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("selection coordinates must be finite")

        width = self.x1 - self.x0
        height = self.y1 - self.y0
        if not isfinite(width) or not isfinite(height):
            raise ValueError("selection rectangle dimensions must be finite")
        if width <= 0 or height <= 0:
            raise ValueError("selection rectangle must have positive non-reversed area")
        return self
