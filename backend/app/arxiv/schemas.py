"""Strict JSON request contract for project-scoped arXiv imports."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.arxiv.reference import normalize_arxiv_reference
from app.ingestion.schemas import ExtractionPipelineConfig


class ArxivDocumentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arxiv_reference: str = Field(min_length=1, max_length=2048)
    title: str | None = Field(default=None, max_length=255)
    extraction_config: ExtractionPipelineConfig | None = None

    @field_validator("arxiv_reference", mode="before")
    @classmethod
    def normalize_reference(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        # Retain only the canonical identifier, never the submitted URL.
        return normalize_arxiv_reference(value).requested_id

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: Any) -> Any:
        if value is None or not isinstance(value, str):
            return value
        normalized = value.strip()
        return normalized or None
