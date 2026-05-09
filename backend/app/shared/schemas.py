from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Rect(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


