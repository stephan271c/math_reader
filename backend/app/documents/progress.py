from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentProcessingProgress(BaseModel):
    phase: Literal["statement_extraction", "indexing", "ocr"]
    completed: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    unit: Literal["parts", "chunks", "pages"]
    message: str | None = None
