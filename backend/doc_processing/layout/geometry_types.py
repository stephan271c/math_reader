from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

BBox2D = tuple[float, float, float, float]


def parse_strict_bbox_2d(value: Any, *, field_path: str) -> BBox2D:
    """Validate stored rectangle coordinates without reordering malformed input."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(
            f"{field_path} must be a list or tuple with exactly four numeric values."
        )
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(
                f"{field_path} must contain only numeric values; "
                f"got {type(item).__name__}."
            )
        number = float(item)
        if not isfinite(number):
            raise ValueError(f"{field_path} must contain only finite numeric values.")
        bbox.append(number)
    x0, y0, x1, y1 = bbox
    if x0 > x1 or y0 > y1:
        raise ValueError(f"{field_path} must satisfy x0 <= x1 and y0 <= y1.")
    return x0, y0, x1, y1


@dataclass(frozen=True, slots=True)
class PdfRect:
    """Finite PDF page-space rectangle satisfying ``x0 <= x1`` and ``y0 <= y1``."""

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
        """Parse finite bbox values, accepting normalized 0..1 boxes at boundaries."""
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"{field_name} must contain exactly four values.")

        values: list[float] = []
        for value in bbox:
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must contain numeric values.")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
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
