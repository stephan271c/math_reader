"""Shared Pydantic schema bases for API response models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    """Base for schemas populated from object attributes instead of dicts."""

    model_config = ConfigDict(from_attributes=True)
