from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlparse

from .client_config import LiteLLMClientConfig, get_client
from .shutdown import (
    is_shutdown_requested,
    reset_shutdown_requested,
    setup_signal_handlers,
)

MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 10.0

logger = logging.getLogger(__name__)

_dotenv_loaded = False


def _load_litellm_runtime():
    global _dotenv_loaded
    if not _dotenv_loaded:
        from dotenv import load_dotenv
        from project_paths import WORKSPACE_ROOT

        load_dotenv(WORKSPACE_ROOT / ".env")
        _dotenv_loaded = True

    from litellm import acompletion
    from litellm.exceptions import APIConnectionError, APIError, RateLimitError

    return acompletion, APIConnectionError, APIError, RateLimitError


async def send_llm_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
) -> dict:
    """Send a request to the OpenAI-compatible endpoint with retries."""
    acompletion, APIConnectionError, APIError, RateLimitError = _load_litellm_runtime()
    retry_delay = INITIAL_RETRY_DELAY

    for attempt in range(MAX_RETRIES):
        try:
            completion = await acompletion(
                custom_llm_provider=client.custom_llm_provider,
                base_url=client.base_url,
                api_key=client.api_key,
                timeout=client.timeout,
                extra_headers=client.extra_headers,
                model=model,
                messages=_request_messages(client, system_prompt, content, model),
                extra_body=client.extra_body,
                **(client.model_kwargs or {}),
            )
            return completion.model_dump()

        except RateLimitError as exc:
            retry_after = None
            if hasattr(exc, "response") and hasattr(exc.response, "headers"):
                retry_after = exc.response.headers.get(
                    "retry-after"
                ) or exc.response.headers.get("Retry-After")
            if attempt < MAX_RETRIES - 1:
                retry_info = f" (Retry-After: {retry_after})" if retry_after else ""
                logger.warning(
                    "Rate limited (attempt %d/%d). Waiting %.1fs...%s",
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                    retry_info,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            raise

        except APIError as exc:
            if attempt < MAX_RETRIES - 1 and exc.status_code >= 500:
                logger.warning(
                    "API error %d (attempt %d/%d). Retrying in %.1fs...",
                    exc.status_code,
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            raise

        except APIConnectionError as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Connection/Timeout error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(exc),
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            raise

        except Exception as exc:
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Unexpected error: %s (attempt %d/%d). Retrying in %.1fs...",
                    str(exc),
                    attempt + 1,
                    MAX_RETRIES,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
                continue
            raise


def _request_messages(
    client: LiteLLMClientConfig,
    system_prompt: str,
    content: str,
    model: str,
) -> list[dict]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    if not _is_openrouter_route(client, model):
        return messages
    return [
        {
            "role": message["role"],
            "content": _openrouter_content_parts(message["content"]),
        }
        for message in messages
    ]


def _openrouter_content_parts(content: Any) -> Any:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return content
    return [
        {"type": "text", "text": item} if isinstance(item, str) else item
        for item in content
    ]


def _is_openrouter_route(client: LiteLLMClientConfig, model: str) -> bool:
    if client.custom_llm_provider == "openrouter":
        return True
    if model.startswith("openrouter/"):
        return True
    hostname = urlparse(client.base_url or "").hostname or ""
    return hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai")


__all__ = [
    "INITIAL_RETRY_DELAY",
    "LiteLLMClientConfig",
    "MAX_RETRIES",
    "get_client",
    "is_shutdown_requested",
    "reset_shutdown_requested",
    "send_llm_request",
    "setup_signal_handlers",
]
