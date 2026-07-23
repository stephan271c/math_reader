"""Strict JSON request contract for project-scoped arXiv imports."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    ValidateAs,
    WithJsonSchema,
    field_validator,
)

from app.ingestion.schemas import ExtractionPipelineConfig
from doc_processing.arxiv import ArxivReference, normalize_arxiv_reference


_ArxivReferenceInput = Annotated[
    str,
    StringConstraints(min_length=1, max_length=2048),
]


def _normalize_arxiv_request_reference(value: str) -> ArxivReference:
    return normalize_arxiv_reference(value)


ArxivRequestReference = Annotated[
    ArxivReference,
    ValidateAs(
        _ArxivReferenceInput,  # type: ignore[arg-type]
        _normalize_arxiv_request_reference,
    ),
    PlainSerializer(lambda value: value.requested_id, return_type=str),
    WithJsonSchema(
        {"type": "string", "minLength": 1, "maxLength": 2048},
        mode="serialization",
    ),
]


class ArxivDocumentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arxiv_reference: ArxivRequestReference
    title: str | None = Field(default=None, max_length=255)
    extraction_config: ExtractionPipelineConfig | None = None

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: Any) -> Any:
        if value is None or not isinstance(value, str):
            return value
        normalized = value.strip()
        return normalized or None
