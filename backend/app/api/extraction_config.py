"""Resolve API-supplied extraction settings into the ingestion config contract.

This boundary keeps route handlers independent of config-source details and
translates Pydantic validation failures into FastAPI request validation errors.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from app.core.config import Settings
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)
from app.projects.extraction_config_forms import extraction_config_from_upload_form


_UPLOAD_FORM_FIELD_ALIASES = {
    "api_key": "extraction_api_key",
    "model": "extraction_model",
    "provider": "extraction_provider",
    "base_url": "extraction_base_url",
    "chunk_limit": "extraction_chunk_limit",
    "reasoning_effort": "extraction_reasoning_effort",
}
_EMPTY_FIELD_ALIASES: Mapping[str, str] = {}


def resolve_request_extraction_config(
    config: ExtractionPipelineConfig | None,
    *,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig | None:
    """Resolve JSON-body extraction settings against application defaults."""
    try:
        return resolve_extraction_pipeline_config(config, settings=settings)
    except ValidationError as exc:
        raise _request_validation_error(exc) from exc


def resolve_upload_extraction_config(
    *,
    api_key: str | None,
    model: str | None,
    provider: str | None,
    base_url: str | None,
    chunk_limit: int | None,
    reasoning_effort: str | None,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig | None:
    """Resolve multipart upload extraction fields against application defaults."""
    try:
        return resolve_extraction_pipeline_config(
            extraction_config_from_upload_form(
                api_key=api_key,
                model=model,
                provider=provider,
                base_url=base_url,
                chunk_limit=chunk_limit,
                reasoning_effort=reasoning_effort,
            ),
            settings=settings,
        )
    except ValidationError as exc:
        raise _request_validation_error(
            exc,
            field_aliases=_UPLOAD_FORM_FIELD_ALIASES,
        ) from exc


def require_request_extraction_config(
    config: ResolvedExtractionPipelineConfig | None,
    *,
    message: str,
) -> ResolvedExtractionPipelineConfig:
    """Report missing required extraction settings as a body validation error."""
    if config is None:
        raise RequestValidationError(
            [
                {
                    "loc": ("body",),
                    "msg": message,
                    "type": "value_error",
                }
            ]
        )
    return config


def _request_validation_error(
    exc: ValidationError,
    *,
    field_aliases: Mapping[str, str] = _EMPTY_FIELD_ALIASES,
) -> RequestValidationError:
    """Preserve Pydantic error details while rooting locations at the request body."""
    return RequestValidationError(
        [_request_error(error, field_aliases=field_aliases) for error in exc.errors()]
    )


def _request_error(
    error: Mapping[str, Any],
    *,
    field_aliases: Mapping[str, str],
) -> dict[str, Any]:
    request_error = dict(error)
    loc = _request_error_loc(request_error.get("loc", ()), field_aliases)
    request_error["loc"] = ("body", *loc)
    return request_error


def _request_error_loc(
    loc: object,
    field_aliases: Mapping[str, str],
) -> tuple[object, ...]:
    if isinstance(loc, str):
        raw_parts: tuple[object, ...] = (loc,)
    else:
        try:
            raw_parts = tuple(loc)  # type: ignore[arg-type]
        except TypeError:
            raw_parts = ()
    if not raw_parts:
        return raw_parts
    first = raw_parts[0]
    if isinstance(first, str):
        # Upload forms use public field names that differ from the shared config model.
        return (field_aliases.get(first, first), *raw_parts[1:])
    return raw_parts
