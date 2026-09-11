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
    AdmittedExtractionPipelineConfig,
    ExtractionPipelineConfig,
)
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind
from app.projects.extraction_config_forms import extraction_config_from_upload_form


_UPLOAD_FORM_FIELD_ALIASES = {
    "chunk_limit": "extraction_chunk_limit",
    "concurrency": "extraction_concurrency",
}
_EMPTY_FIELD_ALIASES: Mapping[str, str] = {}


async def resolve_request_extraction_config(
    config: ExtractionPipelineConfig | None,
    *,
    session: AsyncSession,
    settings: Settings,
) -> AdmittedExtractionPipelineConfig | None:
    """Resolve the backend task route plus browser-owned extraction options."""
    try:
        router = LlmTaskRouter(session)
        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        if not selection.configured:
            return None
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        chunk_override = None if config is None else config.chunk_limit
        has_chunk_override = chunk_override is not None
        return AdmittedExtractionPipelineConfig(
            remote_model_id=route.remote_model_id,
            provider_slug=route.provider_slug,
            api_protocol=route.api_protocol,
            chunk_limit=(
                chunk_override
                if has_chunk_override
                else settings.app_extraction_chunk_max_chars
            ),
            concurrency=(
                config.concurrency
                if config is not None and config.concurrency is not None
                else settings.app_extraction_concurrency
            ),
            reasoning_effort=route.reasoning_effort,
            reasoning_control_kind=route.reasoning_control_kind,
        )
    except ValidationError as exc:
        raise _request_validation_error(exc) from exc


async def resolve_upload_extraction_config(
    *,
    chunk_limit: int | None,
    concurrency: int | None = None,
    session: AsyncSession,
    settings: Settings,
) -> AdmittedExtractionPipelineConfig | None:
    """Resolve multipart options against the backend extraction task route."""
    try:
        return await resolve_request_extraction_config(
            extraction_config_from_upload_form(
                chunk_limit=chunk_limit,
                concurrency=concurrency,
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
    config: AdmittedExtractionPipelineConfig | None,
    *,
    message: str,
) -> AdmittedExtractionPipelineConfig:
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
