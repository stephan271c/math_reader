"""Resolve API-supplied extraction settings into the ingestion config contract.

This boundary keeps route handlers independent of config-source details and
translates Pydantic validation failures into FastAPI request validation errors.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind
from app.projects.extraction_config_forms import extraction_config_from_upload_form


_UPLOAD_FORM_FIELD_ALIASES = {"chunk_limit": "extraction_chunk_limit"}
_EMPTY_FIELD_ALIASES: Mapping[str, str] = {}


async def resolve_request_extraction_config(
    config: ExtractionPipelineConfig | None,
    *,
    session: AsyncSession,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig | None:
    """Resolve the backend task route plus the browser-owned chunk option."""
    try:
        registry = LlmRegistryService(session)
        selection = await registry.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        if not selection.configured:
            return None
        route = await registry.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        api_key = route.api_key
        if api_key is None:
            raise ValueError("Statement extraction requires an API-key credential.")
        chunk_override = None if config is None else config.chunk_limit
        has_chunk_override = chunk_override is not None
        return ResolvedExtractionPipelineConfig(
            api_key=api_key,
            model=route.remote_model_id,
            provider=route.provider_slug,
            base_url=route.base_url,
            chunk_limit=(
                chunk_override
                if has_chunk_override
                else settings.app_extraction_chunk_max_chars
            ),
            reasoning_effort=route.reasoning_effort,
            source="registry" if route.source == "registry" else "environment",
            handoff=(
                "environment"
                if route.source == "environment" and not has_chunk_override
                else "database"
            ),
            provider_id=route.provider_id,
            credential_id=route.credential_id,
            model_id=route.model_id,
        )
    except ValidationError as exc:
        raise _request_validation_error(exc) from exc


async def resolve_upload_extraction_config(
    *,
    chunk_limit: int | None,
    session: AsyncSession,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig | None:
    """Resolve multipart options against the backend extraction task route."""
    try:
        return await resolve_request_extraction_config(
            extraction_config_from_upload_form(
                chunk_limit=chunk_limit,
            ),
            session=session,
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
