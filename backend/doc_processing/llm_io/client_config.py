"""Build LiteLLM client configuration from frontend-provided provider settings.

The config object is a request contract consumed by ``send_llm_request``. It
keeps provider routing and reasoning controls explicit so callers do not need
to know which options belong in LiteLLM ``extra_body`` versus model kwargs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from urllib.parse import urlparse

from doc_processing.llm_io.api_protocol import ApiProtocol, admit_api_protocol
from doc_processing.llm_io.reasoning import ReasoningControlKind
from doc_processing.llm_io.reasoning import validate_reasoning_effort


if TYPE_CHECKING:
    from .request_scheduling import RequestScheduler


@dataclass(slots=True)
class LiteLLMClientConfig:
    """Resolved LiteLLM request settings for one provider configuration."""

    api_key: str = field(repr=False)
    base_url: str | None
    extra_headers: dict[str, str] | None
    custom_llm_provider: str = "openai"
    api_protocol: ApiProtocol = "chat_completions"
    adapter_family: str | None = None
    timeout: float = 1200.0
    retries_after_initial: int = 0
    request_scheduler: RequestScheduler | None = None
    reasoning_effort: str | None = None
    reasoning_control_kind: ReasoningControlKind | None = None
    thinking_enabled: bool = False
    extra_body: dict[str, Any] | None = None
    model_kwargs: dict[str, Any] | None = None

    async def close(self) -> None:
        return None


def build_client_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    custom_llm_provider: str | None = None,
    api_protocol: ApiProtocol = "chat_completions",
    adapter_family: str | None = None,
    timeout: float = 1200.0,
    retries_after_initial: int = 0,
    request_scheduler: RequestScheduler | None = None,
    reasoning_effort: str | None = None,
    reasoning_control_kind: ReasoningControlKind | None = None,
    thinking_enabled: bool = False,
) -> LiteLLMClientConfig:
    """Validate runtime credentials and return provider-specific LiteLLM options."""

    if not api_key:
        raise ValueError(
            "An API key must be dynamically provided from the frontend configuration."
        )

    resolved_base_url = base_url
    resolved_custom_provider = custom_llm_provider or "openai"
    resolved_protocol = admit_api_protocol(api_protocol)
    reasoning_effort = validate_reasoning_effort(reasoning_effort)
    return LiteLLMClientConfig(
        api_key=api_key,
        base_url=resolved_base_url,
        extra_headers=None,
        custom_llm_provider=resolved_custom_provider,
        api_protocol=resolved_protocol,
        adapter_family=adapter_family or resolved_custom_provider,
        timeout=timeout,
        retries_after_initial=0
        if request_scheduler is not None
        else retries_after_initial,
        request_scheduler=request_scheduler,
        reasoning_effort=reasoning_effort,
        reasoning_control_kind=reasoning_control_kind,
        thinking_enabled=thinking_enabled,
        extra_body=_extra_body(
            custom_llm_provider=resolved_custom_provider,
            base_url=resolved_base_url,
            reasoning_effort=reasoning_effort,
        ),
        model_kwargs=_model_kwargs(
            custom_llm_provider=resolved_custom_provider,
            base_url=resolved_base_url,
            reasoning_effort=reasoning_effort,
        ),
    )


def _extra_body(
    *,
    custom_llm_provider: str,
    base_url: str | None,
    reasoning_effort: str | None,
) -> dict[str, Any] | None:
    """Map Z.AI thinking controls to the provider-specific request body."""

    if not _is_zai_route(custom_llm_provider, base_url):
        return None
    thinking = (
        {"type": "disabled"}
        if reasoning_effort == "none"
        else {"type": "enabled", "clear_thinking": False}
    )
    body: dict[str, Any] = {"thinking": thinking}
    if reasoning_effort not in {None, "default", "none"}:
        body["reasoning_effort"] = reasoning_effort
    return body


def _model_kwargs(
    *,
    custom_llm_provider: str,
    base_url: str | None,
    reasoning_effort: str | None,
) -> dict[str, Any] | None:
    """Map non-Z.AI reasoning effort to LiteLLM model kwargs."""

    if _is_zai_route(custom_llm_provider, base_url):
        return None
    if not reasoning_effort:
        return None
    if reasoning_effort == "default":
        return {"thinking": {"type": "enabled"}, "drop_params": True}
    return {"reasoning_effort": reasoning_effort, "drop_params": True}


def _is_zai_route(provider: str, base_url: str | None) -> bool:
    if provider == "zai":
        return True
    if provider not in {"openai", "custom_openai"}:
        return False
    hostname = urlparse(base_url or "").hostname or ""
    return hostname == "z.ai" or hostname.endswith(".z.ai")


__all__ = [
    "LiteLLMClientConfig",
    "build_client_config",
]
