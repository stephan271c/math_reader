"""Pinned LiteLLM retry ownership by concrete provider transport."""

from __future__ import annotations


_OPENAI_SDK_RETRY_PROVIDERS = frozenset(
    {
        "openai",
        "custom_openai",
        "zai",
        "together_ai",
        "cerebras",
    }
)
_LITELLM_WRAPPER_RETRY_PROVIDERS = frozenset(
    {
        "anthropic",
        "deepseek",
        "xai",
        "groq",
        "mistral",
        "openrouter",
    }
)


def litellm_retry_options(
    *,
    custom_llm_provider: str,
    retries_after_initial: int,
    streaming: bool,
    externally_scheduled: bool = False,
) -> dict[str, object]:
    """Select exactly one active retry layer for pinned LiteLLM 1.98."""

    if retries_after_initial < 0:
        raise ValueError("LiteLLM retries after initial must be nonnegative.")
    provider = custom_llm_provider.strip().lower()
    if provider not in (_OPENAI_SDK_RETRY_PROVIDERS | _LITELLM_WRAPPER_RETRY_PROVIDERS):
        raise ValueError(
            f"Unsupported LiteLLM retry provider: {custom_llm_provider!r}."
        )
    if externally_scheduled:
        options: dict[str, object] = {"max_retries": 0, "num_retries": 0}
        if provider in _OPENAI_SDK_RETRY_PROVIDERS:
            # LiteLLM 1.98's Z.ai mapping otherwise drops max_retries, leaving
            # the SDK default of two retries. The adapter consumes it locally.
            options["allowed_openai_params"] = ["max_retries"]
        return options
    if streaming:
        return {"max_retries": 0, "num_retries": 0}
    if provider in _OPENAI_SDK_RETRY_PROVIDERS:
        return {"max_retries": retries_after_initial}
    return {
        "max_retries": 0,
        "num_retries": retries_after_initial,
    }


__all__ = ["litellm_retry_options"]
