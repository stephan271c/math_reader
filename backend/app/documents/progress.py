"""Transient document pipeline progress payload persisted on documents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProviderRecoveryProgress(BaseModel):
    """Current provider slowdown, retained alongside completed chunk counts."""

    mode: Literal["throttled", "recovering"]
    concurrency: int = Field(ge=1)
    limit: int = Field(ge=1)
    retry_after_seconds: int | None = Field(default=None, ge=0)


class DocumentProcessingProgress(BaseModel):
    """User-facing progress snapshot for one active pipeline phase.

    ``total=None`` means the worker has not discovered the final amount of work
    yet.
    """

    phase: Literal["statement_extraction", "embedding", "ocr"]
    completed: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)

    provider_recovery: ProviderRecoveryProgress | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
