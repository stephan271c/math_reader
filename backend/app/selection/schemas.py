from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class Rect(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageRequest(BaseModel):
    page_index: int = Field(ge=0)
    rects: list[Rect] = Field(min_length=1)


class SelectionRunRequest(BaseModel):
    document_id: UUID
    pages: list[SelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)
    raw_pdf_text: str | None = None
    model: str | None = None


class SelectionResolveRequest(BaseModel):
    """Body schema for ``POST /documents/{document_id}/selection/resolve``.

    ``document_id`` comes from the URL path.
    """

    pages: list[SelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)


class ResolvedSelectionResponse(BaseModel):
    document_id: UUID
    text: str
    raw_pdf_text: str
    sentence_indices: list[int]
    source_offsets: dict[str, int | None]
    matched_page_indices: list[int]
    line_regions: list[dict[str, Any]]
    matched_blocks_by_page: list[dict[str, Any]]
    text_match_score: float
    resolution_method: str
