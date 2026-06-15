from __future__ import annotations

from math import isfinite
from typing import Self

from pydantic import BaseModel, field_validator, model_validator


class StrictSelectionRect(BaseModel):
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
    def normalize_and_validate_area(self) -> Self:
        if not all(isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("selection coordinates must be finite")

        x0, x1 = sorted((self.x0, self.x1))
        y0, y1 = sorted((self.y0, self.y1))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("selection rectangle must have positive area")

        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        return self
