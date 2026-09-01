from __future__ import annotations

from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
)
from app.llm_registry.contracts import ProviderModelRef
from doc_processing.llm_io.reasoning import ReasoningEffort


def emergency_extraction_reference(
    *,
    chunk_limit: int = 30_000,
    reasoning_effort: ReasoningEffort | None = None,
) -> ExtractionConfigReference:
    """Build the standard symbolic extraction reference for pipeline tests."""

    return ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug="openai",
            remote_model_id="gpt-test",
        ),
        chunk_limit=chunk_limit,
        api_protocol="chat_completions",
        reasoning_effort=reasoning_effort,
        reasoning_control_kind=None,
    )
