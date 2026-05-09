from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ExtractionPipelineConfig(BaseModel):
    api_key: str = Field(min_length=1)
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    chunk_limit: int = Field(default=10_000, ge=1)

    @field_validator("api_key", "model", "base_url", mode="before")
    @classmethod
    def _strip_required_string(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return value.strip()
