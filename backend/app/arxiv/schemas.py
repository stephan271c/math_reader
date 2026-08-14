"""Strict JSON request contract for project-scoped arXiv imports."""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    ValidateAs,
    WithJsonSchema,
)

from app.ingestion.schemas import ExtractionPipelineConfig
from doc_processing.arxiv import ArxivIdentifier, normalize_arxiv_identifier


_ArxivIdentifierInput = Annotated[
    str,
    StringConstraints(min_length=1, max_length=2048),
]

ArxivRequestIdentifier = Annotated[
    ArxivIdentifier,
    ValidateAs(
        _ArxivIdentifierInput,  # type: ignore[arg-type]
        normalize_arxiv_identifier,
    ),
    PlainSerializer(lambda value: value.requested_id, return_type=str),
    WithJsonSchema(
        {
            "type": "string",
            "minLength": 1,
            "maxLength": 2048,
            "description": (
                "A bare arXiv ID, an arXiv:-prefixed ID, or a recognized arXiv URL; "
                "serialized as the normalized ID."
            ),
        },
        mode="serialization",
    ),
]


class ArxivDocumentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arxiv_identifier: ArxivRequestIdentifier = Field(
        description=(
            "A bare arXiv ID, an arXiv:-prefixed ID, or a recognized arXiv URL; "
            "serialized as the normalized ID."
        )
    )
    extraction_config: ExtractionPipelineConfig | None = None
