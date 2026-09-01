"""Backend-owned API protocol resolution for admitted model identities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import httpx

from app.llm_registry.contracts import (
    ApiKeySecret,
    ApiProtocol,
    normalize_invocation_base_url,
)
from app.llm_registry.provider_catalog import provider_descriptor


_BUNDLED_PROTOCOL_UNSET = object()


class ProtocolResolutionError(ValueError):
    """Raised when configuration cannot prove one safe generation protocol."""


class UnsupportedModelProtocolError(ProtocolResolutionError):
    """Published metadata identifies a non-generation model mode."""


async def resolve_model_api_protocol(
    *,
    provider_slug: str,
    remote_model_id: str,
    base_url: str,
    api_key: ApiKeySecret,
    client: httpx.AsyncClient,
    catalog_protocol: ApiProtocol | None = None,
    bundled_protocol: ApiProtocol | None | object = _BUNDLED_PROTOCOL_UNSET,
    allow_provisional_chat_fallback: bool = False,
) -> ApiProtocol:
    """Resolve one route without guessing or retrying ambiguous failures."""

    published_protocol = published_model_api_protocol(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        catalog_protocol=catalog_protocol,
        bundled_protocol=bundled_protocol,
    )
    if published_protocol is not None:
        return published_protocol

    descriptor = provider_descriptor(provider_slug)
    if allow_provisional_chat_fallback and descriptor.adapter_family in {
        "zai",
        "openai",
        "openai_compatible",
        "openrouter",
    }:
        return "chat_completions"
    if descriptor.adapter_family not in {"openai", "openai_compatible"}:
        raise ProtocolResolutionError(
            "The provider catalog does not identify a supported API protocol for "
            "this model. Refresh the provider catalog or choose another model."
        )

    return await _validate_openai_compatible_protocol(
        remote_model_id=remote_model_id,
        base_url=base_url,
        api_key=api_key,
        client=client,
    )


def published_model_api_protocol(
    *,
    provider_slug: str,
    remote_model_id: str,
    catalog_protocol: ApiProtocol | None = None,
    bundled_protocol: ApiProtocol | None | object = _BUNDLED_PROTOCOL_UNSET,
) -> ApiProtocol | None:
    """Return published route knowledge without issuing a generation request."""

    if catalog_protocol is not None:
        return catalog_protocol
    policy_protocol = provider_descriptor(provider_slug).api_protocol_policy
    if policy_protocol is not None:
        return policy_protocol
    if bundled_protocol is not _BUNDLED_PROTOCOL_UNSET:
        return cast(ApiProtocol | None, bundled_protocol)
    return _litellm_protocol(provider_slug, remote_model_id)


def _litellm_protocol(
    provider_slug: str,
    remote_model_id: str,
) -> ApiProtocol | None:
    descriptor = provider_descriptor(provider_slug)
    litellm_provider = descriptor.litellm_provider
    if litellm_provider is None:
        return None
    try:
        info = _get_litellm_model_info(
            model=remote_model_id,
            custom_llm_provider=litellm_provider,
        )
    except Exception as exc:
        # LiteLLM 1.98 raises a plain Exception for an unmapped identity. The
        # result is only "unknown" here; policy or explicit validation still
        # has to prove the route before the model can be admitted.
        if "This model isn't mapped yet." in str(exc):
            return None
        raise ProtocolResolutionError(
            "LiteLLM model metadata could not be read safely. Try again after "
            "checking the installed model catalog."
        ) from exc
    if not isinstance(info, Mapping):
        raise ProtocolResolutionError(
            "LiteLLM model metadata returned an invalid result."
        )
    mode = info.get("mode")
    if mode == "responses":
        return "responses"
    if mode == "chat":
        return "chat_completions"
    if isinstance(mode, str):
        raise UnsupportedModelProtocolError(
            f"LiteLLM identifies model {remote_model_id!r} as unsupported mode "
            f"{mode!r}."
        )
    return None


def _get_litellm_model_info(
    *, model: str, custom_llm_provider: str
) -> Mapping[str, object]:
    """Call LiteLLM's public metadata API behind one lazy import boundary."""

    from litellm import get_model_info

    return cast(
        Mapping[str, object],
        get_model_info(model=model, custom_llm_provider=custom_llm_provider),
    )


async def _validate_openai_compatible_protocol(
    *,
    remote_model_id: str,
    base_url: str,
    api_key: ApiKeySecret,
    client: httpx.AsyncClient,
) -> ApiProtocol:
    normalized_base_url = normalize_invocation_base_url(base_url)
    if normalized_base_url is None:
        raise ProtocolResolutionError("The provider connection has no base URL.")
    headers = {
        "Authorization": f"Bearer {api_key.get_secret_value()}",
        "Content-Type": "application/json",
    }
    chat_response = await client.post(
        f"{normalized_base_url}/chat/completions",
        headers=headers,
        json={
            "model": remote_model_id,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 8,
            "stream": False,
        },
    )
    if _is_chat_completion(chat_response):
        return "chat_completions"
    if not _explicitly_requires_responses(chat_response):
        raise _unknown_protocol_error()

    responses_response = await client.post(
        f"{normalized_base_url}/responses",
        headers=headers,
        json={
            "model": remote_model_id,
            "input": "Reply with OK.",
            "max_output_tokens": 16,
            "store": False,
            "stream": False,
        },
    )
    if _is_responses_result(responses_response):
        return "responses"
    raise _unknown_protocol_error()


def _is_chat_completion(response: httpx.Response) -> bool:
    if not response.is_success:
        return False
    payload = _json_object(response)
    return payload is not None and isinstance(payload.get("choices"), list)


def _is_responses_result(response: httpx.Response) -> bool:
    if not response.is_success:
        return False
    payload = _json_object(response)
    return payload is not None and (
        payload.get("object") == "response" or isinstance(payload.get("output"), list)
    )


def _explicitly_requires_responses(response: httpx.Response) -> bool:
    payload = _json_object(response)
    if payload is None:
        return False
    raw_error = payload.get("error")
    if not isinstance(raw_error, Mapping):
        return False
    message = raw_error.get("message")
    error_type = raw_error.get("type")
    parameter = raw_error.get("param")
    if (
        not isinstance(message, str)
        or error_type != "invalid_request_error"
        or parameter != "model"
    ):
        return False
    normalized = " ".join(message.casefold().split())
    return (
        "only supported" in normalized
        and "responses" in normalized
        and "chat/completions" in normalized
    )


def _json_object(response: httpx.Response) -> Mapping[str, object] | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, Mapping) else None


def _unknown_protocol_error() -> ProtocolResolutionError:
    return ProtocolResolutionError(
        "The model's API protocol could not be verified. Check the provider "
        "credentials, base URL, and model ID, then try again."
    )


__all__ = [
    "ProtocolResolutionError",
    "UnsupportedModelProtocolError",
    "published_model_api_protocol",
    "resolve_model_api_protocol",
]
