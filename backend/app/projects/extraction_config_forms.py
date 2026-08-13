"""Multipart upload adapter for browser-owned extraction options."""

from __future__ import annotations

from app.ingestion.schemas import ExtractionPipelineConfig


def extraction_config_from_upload_form(
    *,
    chunk_limit: int | None,
) -> ExtractionPipelineConfig | None:
    """Return a request config only when the form supplies an override field."""
    if chunk_limit is None:
        return None
    return ExtractionPipelineConfig(chunk_limit=chunk_limit)
