"""Model-context limits and automatic-compaction preference semantics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import litellm


CompactionThresholdSource = Literal["default", "override"]
DEFAULT_COMPACTION_PERCENT = 90
MAX_DEFAULT_COMPACTION_THRESHOLD_TOKENS = 300_000
MIN_CONTEXT_LIMIT_TOKENS = 2
MAX_CONTEXT_LIMIT_TOKENS = 2_147_483_647

_litellm_model_cost_snapshot: Mapping[str, object] = MappingProxyType(
    dict(litellm.model_cost)
)


def litellm_model_cost_snapshot() -> Mapping[str, object]:
    """Return the application-owned LiteLLM metadata for this process."""

    return _litellm_model_cost_snapshot


def publish_refreshed_litellm_model_cost(
    refreshed_model_cost: Mapping[str, object],
) -> None:
    """Publish refreshed metadata while retaining useful bundled entries."""

    global _litellm_model_cost_snapshot
    merged_model_cost = dict(_litellm_model_cost_snapshot)
    for model_key, refreshed_metadata in refreshed_model_cost.items():
        if model_key in merged_model_cost:
            publish_entry = _refreshed_collision_is_usable(
                model_key,
                existing_metadata=merged_model_cost[model_key],
                refreshed_metadata=refreshed_metadata,
            )
        else:
            publish_entry = _refreshed_new_entry_preserves_existing_lookup(
                merged_model_cost,
                model_key=model_key,
                refreshed_metadata=refreshed_metadata,
            )
        if publish_entry:
            merged_model_cost[model_key] = refreshed_metadata
    _litellm_model_cost_snapshot = MappingProxyType(merged_model_cost)


def _refreshed_new_entry_preserves_existing_lookup(
    model_cost: Mapping[str, object],
    *,
    model_key: str,
    refreshed_metadata: object,
) -> bool:
    provider_slug, remote_model_id = _litellm_model_reference(
        model_key, provider_slug=None
    )
    existing_limit = context_limit_tokens_from_litellm_model_cost(
        model_cost,
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
    )
    if existing_limit is None:
        return True
    candidate_model_cost = {**model_cost, model_key: refreshed_metadata}
    return (
        context_limit_tokens_from_litellm_model_cost(
            candidate_model_cost,
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
        )
        is not None
    )


def _refreshed_collision_is_usable(
    model_key: str,
    *,
    existing_metadata: object,
    refreshed_metadata: object,
) -> bool:
    existing_provider = _litellm_provider_from_metadata(existing_metadata)
    provider_slug, remote_model_id = _litellm_model_reference(
        model_key, provider_slug=existing_provider
    )
    existing_entry_is_usable = (
        context_limit_tokens_from_litellm_model_cost(
            {model_key: existing_metadata},
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
        )
        is not None
    )
    refreshed_provider = _litellm_provider_from_metadata(refreshed_metadata)
    if (
        existing_entry_is_usable
        and existing_provider is None
        and refreshed_provider is not None
    ):
        return False
    if not existing_entry_is_usable:
        provider_slug, remote_model_id = _litellm_model_reference(
            model_key,
            provider_slug=refreshed_provider,
        )

    return (
        context_limit_tokens_from_litellm_model_cost(
            {model_key: refreshed_metadata},
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
        )
        is not None
    )


def _litellm_provider_from_metadata(metadata: object) -> str | None:
    if not isinstance(metadata, Mapping):
        return None
    provider = metadata.get("litellm_provider")
    if not isinstance(provider, str) or not provider:
        return None
    return provider.replace("_", "-")


def _litellm_model_reference(
    model_key: str, *, provider_slug: str | None
) -> tuple[str, str]:
    key_provider, separator, key_remote_model_id = model_key.partition("/")
    if provider_slug is None:
        return (
            (key_provider, key_remote_model_id) if separator else ("unknown", model_key)
        )
    if (
        separator
        and provider_slug.replace("-", "_").casefold() == key_provider.casefold()
    ):
        return provider_slug, key_remote_model_id
    return provider_slug, model_key


def validate_context_limit_tokens(context_limit_tokens: int) -> int:
    """Admit one explicit context limit that yields a positive default."""

    if not isinstance(context_limit_tokens, int) or isinstance(
        context_limit_tokens, bool
    ):
        raise ValueError("context limit must be an integer")
    if context_limit_tokens < MIN_CONTEXT_LIMIT_TOKENS:
        raise ValueError(
            f"context limit must be at least {MIN_CONTEXT_LIMIT_TOKENS} tokens"
        )
    if context_limit_tokens > MAX_CONTEXT_LIMIT_TOKENS:
        raise ValueError(
            f"context limit must be at most {MAX_CONTEXT_LIMIT_TOKENS} tokens"
        )
    return context_limit_tokens


def default_compaction_threshold_tokens(context_limit_tokens: int) -> int:
    """Return the product default for one positive model context limit."""

    context_limit_tokens = validate_context_limit_tokens(context_limit_tokens)
    return min(
        context_limit_tokens * DEFAULT_COMPACTION_PERCENT // 100,
        MAX_DEFAULT_COMPACTION_THRESHOLD_TOKENS,
    )


@dataclass(frozen=True, slots=True)
class ResolvedModelContext:
    context_limit_tokens: int
    effective_compaction_threshold_tokens: int
    compaction_threshold_source: CompactionThresholdSource

    def __post_init__(self) -> None:
        validate_context_limit_tokens(self.context_limit_tokens)
        if (
            not 1
            <= self.effective_compaction_threshold_tokens
            <= self.context_limit_tokens
        ):
            raise ValueError("compaction threshold must be within the context limit")


def resolve_model_context(
    *,
    context_limit_tokens: int | None,
    compaction_threshold_tokens_override: int | None,
) -> ResolvedModelContext | None:
    """Resolve stored preference values without manufacturing an unknown limit."""

    if context_limit_tokens is None:
        if compaction_threshold_tokens_override is not None:
            raise ValueError("a compaction override requires a context limit")
        return None
    default = default_compaction_threshold_tokens(context_limit_tokens)
    if compaction_threshold_tokens_override is None:
        return ResolvedModelContext(context_limit_tokens, default, "default")
    if not 1 <= compaction_threshold_tokens_override <= context_limit_tokens:
        raise ValueError("compaction override must be within the context limit")
    return ResolvedModelContext(
        context_limit_tokens,
        compaction_threshold_tokens_override,
        "override",
    )


def context_limit_tokens_from_litellm_model_cost(
    model_cost: Mapping[str, object],
    *,
    provider_slug: str,
    remote_model_id: str,
) -> int | None:
    """Return one admitted limit from a supplied LiteLLM metadata snapshot."""

    if provider_slug == "openai-compatible":
        return None
    provider = provider_slug.replace("-", "_")
    metadata: Mapping[str, object] | None = None
    candidates = (f"{provider}/{remote_model_id}", remote_model_id)
    for candidate in candidates:
        value = model_cost.get(candidate)
        if isinstance(value, Mapping):
            metadata = value
            break
    if metadata is None:
        casefolded = {candidate.casefold() for candidate in candidates}
        for key, value in model_cost.items():
            if (
                isinstance(key, str)
                and key.casefold() in casefolded
                and isinstance(value, Mapping)
            ):
                metadata = value
                break
    if metadata is None:
        return None
    metadata_provider = metadata.get("litellm_provider")
    if metadata_provider is not None and metadata_provider not in {
        provider,
        provider_slug,
    }:
        return None
    value = metadata.get("max_input_tokens")
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < MIN_CONTEXT_LIMIT_TOKENS
        or value > MAX_CONTEXT_LIMIT_TOKENS
    ):
        return None
    return value


def litellm_context_limit_tokens(
    *, provider_slug: str, remote_model_id: str
) -> int | None:
    """Return admitted LiteLLM max-input metadata for known native models."""

    return context_limit_tokens_from_litellm_model_cost(
        litellm_model_cost_snapshot(),
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
    )
