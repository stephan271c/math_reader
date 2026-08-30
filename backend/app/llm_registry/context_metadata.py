"""Best-effort repair of unresolved model context metadata."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
import logging

import httpx
import litellm
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.llm_registry.model_context import (
    context_limit_tokens_from_litellm_model_cost,
    litellm_model_cost_snapshot,
    publish_refreshed_litellm_model_cost,
)
from app.llm_registry.models import LlmModelContextPreference


logger = logging.getLogger(__name__)

MODEL_CONTEXT_METADATA_FETCH_ATTEMPTS = 3
MODEL_CONTEXT_METADATA_FETCH_TIMEOUT_SECONDS = 5.0
MODEL_CONTEXT_METADATA_RETRY_DELAYS_SECONDS = (0.25, 0.75)
MODEL_CONTEXT_METADATA_IPV4_LOCAL_ADDRESS = "0.0.0.0"
_RETRYABLE_HTTP_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}

ModelCostMap = Mapping[str, object]
ModelCostMapFetcher = Callable[[], Awaitable[ModelCostMap | None]]
Sleeper = Callable[[float], Awaitable[None]]


def build_litellm_metadata_http_client() -> httpx.AsyncClient:
    """Build the pooled IPv4 client for the flaky GitHub metadata route."""

    transport = httpx.AsyncHTTPTransport(
        local_address=MODEL_CONTEXT_METADATA_IPV4_LOCAL_ADDRESS
    )
    return httpx.AsyncClient(
        transport=transport,
        timeout=MODEL_CONTEXT_METADATA_FETCH_TIMEOUT_SECONDS,
    )


async def fetch_remote_litellm_model_cost_map(
    *,
    client: httpx.AsyncClient | None = None,
    sleep: Sleeper = asyncio.sleep,
) -> ModelCostMap | None:
    """Fetch one valid metadata map, retrying only transient failures."""

    owned_client = client is None
    client = client or build_litellm_metadata_http_client()
    url = litellm.model_cost_map_url
    try:
        for attempt in range(1, MODEL_CONTEXT_METADATA_FETCH_ATTEMPTS + 1):
            try:
                response = await client.get(url)
                if response.status_code >= 400:
                    if response.status_code not in _RETRYABLE_HTTP_STATUS_CODES:
                        logger.warning(
                            "LiteLLM context metadata refresh was rejected with HTTP %d; "
                            "not retrying.",
                            response.status_code,
                        )
                        return None
                    response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or not payload:
                    raise ValueError("metadata response was not a non-empty object")
                return payload
            except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
                if attempt == MODEL_CONTEXT_METADATA_FETCH_ATTEMPTS:
                    logger.warning(
                        "LiteLLM context metadata refresh failed after %d attempts: %s",
                        attempt,
                        exc,
                    )
                    return None
                logger.warning(
                    "LiteLLM context metadata refresh attempt %d/%d failed: %s; "
                    "retrying.",
                    attempt,
                    MODEL_CONTEXT_METADATA_FETCH_ATTEMPTS,
                    exc,
                )
                await sleep(MODEL_CONTEXT_METADATA_RETRY_DELAYS_SECONDS[attempt - 1])
    finally:
        if owned_client:
            await client.aclose()


async def reconcile_missing_model_context_limits(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    fetch_model_cost_map: ModelCostMapFetcher = fetch_remote_litellm_model_cost_map,
) -> int:
    """Fill known native-model limits without overwriting an explicit value."""

    refreshed_model_cost = await fetch_model_cost_map()
    if refreshed_model_cost is not None:
        publish_refreshed_litellm_model_cost(refreshed_model_cost)
    model_cost = litellm_model_cost_snapshot()

    async with session_factory() as session:
        unresolved = list(
            (
                await session.scalars(
                    select(LlmModelContextPreference).where(
                        LlmModelContextPreference.context_limit_tokens.is_(None),
                        LlmModelContextPreference.provider_slug != "openai-compatible",
                    )
                )
            ).all()
        )
        if not unresolved:
            return 0

        limits: dict[tuple[str, str], int] = {}
        for preference in unresolved:
            limit = context_limit_tokens_from_litellm_model_cost(
                model_cost,
                provider_slug=preference.provider_slug,
                remote_model_id=preference.remote_model_id,
            )
            if limit is not None:
                limits[(preference.provider_slug, preference.remote_model_id)] = limit

        for (provider_slug, remote_model_id), limit in limits.items():
            await session.execute(
                update(LlmModelContextPreference)
                .where(
                    LlmModelContextPreference.provider_slug == provider_slug,
                    LlmModelContextPreference.remote_model_id == remote_model_id,
                    LlmModelContextPreference.context_limit_tokens.is_(None),
                )
                .values(context_limit_tokens=limit)
            )
        if limits:
            await session.commit()
            logger.info("Reconciled %d model context limit(s).", len(limits))
        return len(limits)
