from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from litellm import acompletion
from litellm.exceptions import APIConnectionError, APIError, RateLimitError

from project_paths import PROMPTS_ROOT, WORKSPACE_ROOT

load_dotenv(WORKSPACE_ROOT / ".env")

DEFAULT_PROMPT_FILE = PROMPTS_ROOT / "extract_statements.md"
DEFAULT_DELAY_SECONDS = 15.0
DEFAULT_DELAY_AFTER_REQUEST = 5.0
DEFAULT_CONCURRENCY = 3
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 10.0

logger = logging.getLogger(__name__)

_shutdown_requested = False


@dataclass(slots=True)
class LiteLLMClientConfig:
    api_key: str
    base_url: str
    extra_headers: dict[str, str]
    custom_llm_provider: str = "openai"
    timeout: float = 1200.0
    thinking: dict[str, Any] | None = None

    async def close(self) -> None:
        return None


def reset_shutdown_requested() -> None:
    global _shutdown_requested
    _shutdown_requested = False


def is_shutdown_requested() -> bool:
    return _shutdown_requested


def setup_signal_handlers(active_logger: logging.Logger | None = None) -> None:
    """Install signal handlers that wait for in-flight requests to complete."""
    log = active_logger or logger

    def signal_handler(signum, frame):  # noqa: ARG001
        global _shutdown_requested
        if _shutdown_requested:
            log.warning("Force quit! (press Ctrl+C again for immediate exit)")
            sys.exit(1)
        log.info("\nShutdown requested. Waiting for in-flight requests to complete...")
        log.info("(Press Ctrl+C again to force quit)")
        _shutdown_requested = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def get_client() -> LiteLLMClientConfig:
    """Create a LiteLLM client config using the repo's environment settings."""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "LLM_API_KEY (or OPENROUTER_API_KEY) not found in environment. "
            "Please add it to your .env file."
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.z.ai/api/coding/paas/v4")
    custom_llm_provider = os.getenv("LITELLM_CUSTOM_PROVIDER", "openai")
    return LiteLLMClientConfig(
        api_key=api_key,
        base_url=base_url,
        extra_headers={
            "HTTP-Referer": "https://github.com/arxiv-coding-agent",
            "X-Title": "ArXiv Coding Agent",
        },
        custom_llm_provider=custom_llm_provider,
        thinking={"type": "enabled"},
    )


async def send_llm_request(
    client: LiteLLMClientConfig,
    content: str,
    system_prompt: str,
    model: str,
) -> dict:
    """Send a request to the OpenAI-compatible endpoint with retries."""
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
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                extra_body={"thinking": client.thinking} if client.thinking else None,
            )
            return completion.model_dump()

        except RateLimitError as exc:
            retry_after = None
            if hasattr(exc, "response") and hasattr(exc.response, "headers"):
                retry_after = exc.response.headers.get("retry-after") or exc.response.headers.get("Retry-After")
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


__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_DELAY_AFTER_REQUEST",
    "DEFAULT_DELAY_SECONDS",
    "DEFAULT_PROMPT_FILE",
    "INITIAL_RETRY_DELAY",
    "MAX_RETRIES",
    "get_client",
    "is_shutdown_requested",
    "reset_shutdown_requested",
    "send_llm_request",
    "setup_signal_handlers",
]
