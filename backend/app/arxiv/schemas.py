"""Strict JSON request contract for project-scoped arXiv imports."""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    PlainSerializer,
    StringConstraints,
    ValidateAs,
    WithJsonSchema,
)

from app.ingestion.schemas import ExtractionPipelineConfig
from doc_processing.arxiv import ArxivReference, normalize_arxiv_reference


_ArxivReferenceInput = Annotated[
    str,
    StringConstraints(min_length=1, max_length=2048),
]

ArxivRequestReference = Annotated[
    ArxivReference,
    ValidateAs(
        _ArxivReferenceInput,  # type: ignore[arg-type]
        normalize_arxiv_reference,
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
    extraction_config: ExtractionPipelineConfig | None = None
