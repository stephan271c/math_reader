"""Model-context limits and automatic-compaction preference semantics."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Literal

import litellm


CompactionThresholdSource = Literal["default", "override"]
DEFAULT_COMPACTION_PERCENT = 90
MAX_DEFAULT_COMPACTION_THRESHOLD_TOKENS = 300_000


def default_compaction_threshold_tokens(context_limit_tokens: int) -> int:
    """Return the product default for one positive model context limit."""

    if not isinstance(context_limit_tokens, int) or isinstance(
        context_limit_tokens, bool
    ):
        raise ValueError("context limit must be an integer")
    if context_limit_tokens < 1:
        raise ValueError("context limit must be positive")
    return min(
        context_limit_tokens * DEFAULT_COMPACTION_PERCENT // 100,
        MAX_DEFAULT_COMPACTION_THRESHOLD_TOKENS,
    )


@dataclass(frozen=True, slots=True)
class ResolvedModelContext:
    context_limit_tokens: int | None
    effective_compaction_threshold_tokens: int | None
    compaction_threshold_source: CompactionThresholdSource | None

    @property
    def available(self) -> bool:
        return self.context_limit_tokens is not None


def resolve_model_context(
    *,
    context_limit_tokens: int | None,
    compaction_threshold_tokens_override: int | None,
) -> ResolvedModelContext:
    """Resolve stored preference values without manufacturing an unknown limit."""

    if context_limit_tokens is None:
        if compaction_threshold_tokens_override is not None:
            raise ValueError("a compaction override requires a context limit")
        return ResolvedModelContext(None, None, None)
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


def litellm_context_limit_tokens(
    *, provider_slug: str, remote_model_id: str
) -> int | None:
    """Return admitted LiteLLM max-input metadata for known native models."""

    if provider_slug == "openai-compatible":
        return None
    provider = provider_slug.replace("-", "_")
    metadata: Mapping[str, object] | None = None
    candidates = (f"{provider}/{remote_model_id}", remote_model_id)
    for candidate in candidates:
        value = litellm.model_cost.get(candidate)
        if isinstance(value, Mapping):
            metadata = value
            break
    if metadata is None:
        casefolded = {candidate.casefold() for candidate in candidates}
        for key, value in litellm.model_cost.items():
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
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        return None
    return value
