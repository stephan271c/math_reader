"""Transient document pipeline progress payload persisted on documents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentProcessingProgress(BaseModel):
    """User-facing progress snapshot for one active pipeline phase.

    ``total=None`` means the worker has not discovered the final amount of work
    yet.
    """

    phase: Literal["statement_extraction", "embedding", "ocr"]
    completed: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    unit: Literal["parts", "chunks", "pages"]
    message: str | None = None
