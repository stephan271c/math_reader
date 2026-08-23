from __future__ import annotations

from app.ingestion.extraction_config_handoff import (
    EnvironmentExtractionConfigReference,
    ExtractionConfigReference,
)
from doc_processing.llm_io.reasoning import ReasoningEffort


def emergency_extraction_reference(
    *,
    chunk_limit: int = 30_000,
    reasoning_effort: ReasoningEffort | None = None,
) -> EnvironmentExtractionConfigReference:
    """Build a complete frozen emergency route for pipeline tests."""

    return ExtractionConfigReference.environment(
        provider_slug="openai",
        remote_model_id="gpt-test",
        adapter_family="openai",
        base_url="https://api.openai.com/v1",
        chunk_limit=chunk_limit,
        reasoning_effort=reasoning_effort,
    )
