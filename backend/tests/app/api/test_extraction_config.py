from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ingestion.schemas import ExtractionPipelineConfig


def test_extraction_request_accepts_only_browser_owned_chunk_limit() -> None:
    assert ExtractionPipelineConfig(chunk_limit=12_000).model_dump() == {
        "chunk_limit": 12_000
    }


@pytest.mark.parametrize(
    "field",
    ["api_key", "model", "provider", "base_url", "reasoning_effort"],
)
def test_extraction_request_rejects_provider_route_and_secret_fields(
    field: str,
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ExtractionPipelineConfig.model_validate({field: "forbidden"})
