from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True, slots=True)
class PdfRect:
    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def from_bbox(
        cls,
        bbox: Any,
        *,
        page_width: float | None = None,
        page_height: float | None = None,
        field_name: str = "bbox_2d",
    ) -> PdfRect:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"{field_name} must contain exactly four values.")

        values: list[float] = []
        for value in bbox:
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must contain numeric values.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field_name} must contain numeric values.") from exc
            if not isfinite(number):
                raise ValueError(f"{field_name} must contain finite values.")
            values.append(number)

        x0, y0, x1, y1 = values
        if (
            page_width
            and page_height
            and page_width > 1.0
            and page_height > 1.0
            and max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5
        ):
            x0 *= page_width
            x1 *= page_width
            y0 *= page_height
            y1 *= page_height

        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        return cls(left, top, right, bottom)

    @property
    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.x0, self.y0, self.x1, self.y1

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]
