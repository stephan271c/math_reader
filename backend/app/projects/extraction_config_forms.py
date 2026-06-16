from __future__ import annotations

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.ingestion.schemas import ExtractionPipelineConfig


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def extraction_config_from_upload_form(
    *,
    api_key: str | None,
    model: str | None,
    provider: str | None,
    base_url: str | None,
    chunk_limit: int | None,
    reasoning_effort: str | None = None,
) -> ExtractionPipelineConfig | None:
    normalized_api_key = _blank_to_none(api_key)
    normalized_model = _blank_to_none(model)
    normalized_provider = _blank_to_none(provider)
    normalized_base_url = _blank_to_none(base_url)
    normalized_reasoning_effort = _blank_to_none(reasoning_effort)
    if all(
        value is None
        for value in (
            normalized_api_key,
            normalized_model,
            normalized_provider,
            normalized_base_url,
            chunk_limit,
            normalized_reasoning_effort,
        )
    ):
        return None
    config_kwargs: dict[str, object] = {
        "api_key": normalized_api_key,
        "model": normalized_model,
        "base_url": normalized_base_url,
    }
    if chunk_limit is not None:
        config_kwargs["chunk_limit"] = chunk_limit
    if normalized_provider is not None:
        config_kwargs["provider"] = normalized_provider
    if normalized_reasoning_effort is not None:
        config_kwargs["reasoning_effort"] = normalized_reasoning_effort
    try:
        return ExtractionPipelineConfig(**config_kwargs)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
