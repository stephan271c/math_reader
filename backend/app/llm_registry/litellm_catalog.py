"""Immutable projection of LiteLLM's bundled, version-pinned model metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import cache
from importlib.metadata import distribution
import json
import math
from types import MappingProxyType
from typing import Final, Literal, cast

from app.llm_registry.contracts import ApiProtocol, admit_remote_model_id
from app.llm_registry.provider_catalog import (
    PROVIDER_DESCRIPTORS,
    ProviderDescriptor,
)


CatalogCostUnit = Literal["usd_per_token"]
CatalogSource = Literal["litellm"]
CatalogModality = Literal["text", "image", "audio", "video"]
_KNOWN_MODALITIES: Final = frozenset({"text", "image", "audio", "video"})
_CHAT_MODES: Final = frozenset({"chat", "responses"})
_EXPLICITLY_UNSUPPORTED_MODES: Final = frozenset(
    {
        "audio_speech",
        "audio_transcription",
        "completion",
        "embedding",
        "image_edit",
        "image_generation",
        "moderation",
        "ocr",
        "realtime",
        "rerank",
        "search",
        "vector_store",
        "video_generation",
    }
)
_NON_CHAT_MODEL_MARKERS: Final = (
    "moderation",
    "prompt-guard",
    "prompt_guard",
    "llama-guard",
    "llama_guard",
    "safeguard",
)
_BUNDLED_CATALOG_PATH: Final = "litellm/model_prices_and_context_window_backup.json"


@dataclass(frozen=True, slots=True)
class CatalogCostEstimates:
    """Non-authoritative LiteLLM estimates, explicitly measured per token."""

    unit: CatalogCostUnit
    input: float | None
    output: float | None
    cache_read_input: float | None
    cache_creation_input: float | None


@dataclass(frozen=True, slots=True)
class CatalogModel:
    """Closed model metadata admitted from the much larger LiteLLM record."""

    provider_slug: str
    remote_model_id: str
    display_name: str
    api_protocol: ApiProtocol
    maximum_output_tokens: int | None
    costs: CatalogCostEstimates
    input_modalities: tuple[CatalogModality, ...] | None
    output_modalities: tuple[CatalogModality, ...] | None
    deprecated: bool


@dataclass(frozen=True, slots=True)
class LiteLlmCatalogSnapshot:
    """One immutable process snapshot, grouped by application provider slug."""

    source: CatalogSource
    revision: str
    models_by_provider: Mapping[str, tuple[CatalogModel, ...]]
    deprecated_models_by_provider: Mapping[str, tuple[CatalogModel, ...]]
    unsupported_model_ids_by_provider: Mapping[str, frozenset[str]]

    def models_for_provider(
        self,
        provider_slug: str,
        *,
        include_deprecated: bool = False,
    ) -> tuple[CatalogModel, ...]:
        current = self.models_by_provider.get(provider_slug, ())
        if not include_deprecated:
            return current
        deprecated = self.deprecated_models_by_provider.get(provider_slug, ())
        return tuple(
            sorted((*current, *deprecated), key=lambda item: item.remote_model_id)
        )

    def find_model(
        self,
        provider_slug: str,
        remote_model_id: str,
        *,
        include_deprecated: bool = False,
    ) -> CatalogModel | None:
        admitted_id = admit_remote_model_id(remote_model_id)
        return next(
            (
                model
                for model in self.models_for_provider(
                    provider_slug,
                    include_deprecated=include_deprecated,
                )
                if model.remote_model_id == admitted_id
            ),
            None,
        )

    def explicitly_unsupported(self, provider_slug: str, remote_model_id: str) -> bool:
        return admit_remote_model_id(remote_model_id) in (
            self.unsupported_model_ids_by_provider.get(provider_slug, frozenset())
        )


@dataclass(frozen=True, slots=True)
class _ProjectedCandidate:
    raw_model_key: str
    had_matching_outer_prefix: bool
    model: CatalogModel


@dataclass(frozen=True, slots=True)
class _ProjectedIdentity:
    raw_model_key: str
    record: Mapping[object, object]
    descriptor: ProviderDescriptor
    remote_model_id: str
    had_matching_outer_prefix: bool


def build_litellm_catalog_snapshot(
    raw_metadata: Mapping[object, object],
    *,
    revision: str,
    source: CatalogSource = "litellm",
    descriptors: Mapping[str, ProviderDescriptor] = PROVIDER_DESCRIPTORS,
    as_of: date | None = None,
) -> LiteLlmCatalogSnapshot:
    """Project malformed-tolerant LiteLLM metadata to an immutable closed shape."""

    snapshot_date = as_of or date.today()
    descriptor_by_litellm_provider = {
        _normalize_provider_identifier(descriptor.litellm_provider): descriptor
        for descriptor in descriptors.values()
        if descriptor.catalog_strategy == "litellm"
    }
    candidates_by_provider: dict[str, dict[str, list[_ProjectedCandidate]]] = {
        slug: {} for slug in descriptors
    }
    unsupported_by_provider: dict[str, set[str]] = {slug: set() for slug in descriptors}

    for raw_key, raw_record in raw_metadata.items():
        identity = _project_identity(
            raw_key,
            raw_record,
            descriptor_by_litellm_provider=descriptor_by_litellm_provider,
        )
        if identity is None:
            continue
        if _is_explicitly_unsupported(identity):
            unsupported_by_provider[identity.descriptor.slug].add(
                identity.remote_model_id
            )
            continue
        candidate = _project_candidate(
            identity,
            as_of=snapshot_date,
        )
        if candidate is None:
            continue
        provider_models = candidates_by_provider[candidate.model.provider_slug]
        provider_models.setdefault(candidate.model.remote_model_id, []).append(
            candidate
        )

    current_by_provider: dict[str, tuple[CatalogModel, ...]] = {}
    deprecated_by_provider: dict[str, tuple[CatalogModel, ...]] = {}
    for provider_slug in descriptors:
        current: list[CatalogModel] = []
        deprecated: list[CatalogModel] = []
        for remote_model_id in sorted(candidates_by_provider[provider_slug]):
            if remote_model_id in unsupported_by_provider[provider_slug]:
                continue
            aliases = candidates_by_provider[provider_slug][remote_model_id]
            selected = min(
                aliases,
                key=lambda candidate: (
                    candidate.model.deprecated,
                    candidate.had_matching_outer_prefix,
                    candidate.raw_model_key,
                ),
            ).model
            (deprecated if selected.deprecated else current).append(selected)
        current_by_provider[provider_slug] = tuple(current)
        deprecated_by_provider[provider_slug] = tuple(deprecated)

    return LiteLlmCatalogSnapshot(
        source=source,
        revision=revision,
        models_by_provider=MappingProxyType(current_by_provider),
        deprecated_models_by_provider=MappingProxyType(deprecated_by_provider),
        unsupported_model_ids_by_provider=MappingProxyType(
            {
                provider_slug: frozenset(model_ids)
                for provider_slug, model_ids in unsupported_by_provider.items()
            }
        ),
    )


def _project_identity(
    raw_key: object,
    raw_record: object,
    *,
    descriptor_by_litellm_provider: Mapping[str, ProviderDescriptor],
) -> _ProjectedIdentity | None:
    try:
        if not isinstance(raw_key, str) or not isinstance(raw_record, Mapping):
            return None
        raw_provider = raw_record.get("litellm_provider")
        if not isinstance(raw_provider, str):
            return None
        descriptor = descriptor_by_litellm_provider.get(
            _normalize_provider_identifier(raw_provider)
        )
        if descriptor is None:
            return None
        remote_model_id, had_matching_outer_prefix = _normalize_remote_model_id(
            raw_key,
            descriptor.litellm_provider,
        )
        return _ProjectedIdentity(
            raw_model_key=raw_key,
            record=raw_record,
            descriptor=descriptor,
            remote_model_id=remote_model_id,
            had_matching_outer_prefix=had_matching_outer_prefix,
        )
    except ValueError:
        return None


def _is_explicitly_unsupported(identity: _ProjectedIdentity) -> bool:
    mode = identity.record.get("mode")
    if not isinstance(mode, str):
        return False
    if mode in _EXPLICITLY_UNSUPPORTED_MODES:
        return True
    if mode not in _CHAT_MODES:
        return False
    if _has_non_chat_model_marker(identity.remote_model_id):
        return True
    try:
        input_modalities = _admit_modalities(
            identity.record.get("supported_modalities")
        )
        output_modalities = _admit_modalities(
            identity.record.get("supported_output_modalities")
        )
    except ValueError:
        return False
    return (input_modalities is not None and "text" not in input_modalities) or (
        output_modalities is not None and "text" not in output_modalities
    )


def _has_non_chat_model_marker(remote_model_id: str) -> bool:
    normalized_model_id = remote_model_id.casefold()
    return any(marker in normalized_model_id for marker in _NON_CHAT_MODEL_MARKERS)


@cache
def litellm_catalog_snapshot() -> LiteLlmCatalogSnapshot:
    """Load the installed LiteLLM backup once without importing its network loader."""

    package = distribution("litellm")
    catalog_path = package.locate_file(_BUNDLED_CATALOG_PATH)
    loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise RuntimeError("LiteLLM's bundled model catalog must be an object.")
    return build_litellm_catalog_snapshot(
        loaded,
        revision=f"litellm-{package.version}",
    )


def _project_candidate(
    identity: _ProjectedIdentity,
    *,
    as_of: date,
) -> _ProjectedCandidate | None:
    try:
        mode = identity.record.get("mode")
        if mode not in _CHAT_MODES:
            return None
        input_modalities = _admit_modalities(
            identity.record.get("supported_modalities")
        )
        output_modalities = _admit_modalities(
            identity.record.get("supported_output_modalities")
        )
        if (input_modalities is not None and "text" not in input_modalities) or (
            output_modalities is not None and "text" not in output_modalities
        ):
            return None

        deprecated = _is_deprecated(identity.record, as_of=as_of)
        model = CatalogModel(
            provider_slug=identity.descriptor.slug,
            remote_model_id=identity.remote_model_id,
            display_name=identity.remote_model_id,
            api_protocol=("responses" if mode == "responses" else "chat_completions"),
            maximum_output_tokens=_maximum_output_tokens(identity.record),
            costs=CatalogCostEstimates(
                unit="usd_per_token",
                input=_optional_nonnegative_number(
                    identity.record.get("input_cost_per_token")
                ),
                output=_optional_nonnegative_number(
                    identity.record.get("output_cost_per_token")
                ),
                cache_read_input=_optional_nonnegative_number(
                    identity.record.get("cache_read_input_token_cost")
                ),
                cache_creation_input=_optional_nonnegative_number(
                    identity.record.get("cache_creation_input_token_cost")
                ),
            ),
            input_modalities=input_modalities,
            output_modalities=output_modalities,
            deprecated=deprecated,
        )
        return _ProjectedCandidate(
            raw_model_key=identity.raw_model_key,
            had_matching_outer_prefix=identity.had_matching_outer_prefix,
            model=model,
        )
    except (TypeError, ValueError):
        return None


def _normalize_provider_identifier(value: str | None) -> str:
    if not isinstance(value, str):
        raise ValueError("LiteLLM provider identifier must be a string.")
    normalized = value.strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("LiteLLM provider identifier must be nonblank.")
    return normalized


def _normalize_remote_model_id(
    raw_model_key: str,
    litellm_provider: str | None,
) -> tuple[str, bool]:
    admitted_key = admit_remote_model_id(raw_model_key)
    prefix, separator, remainder = admitted_key.partition("/")
    provider = _normalize_provider_identifier(litellm_provider)
    if separator and _normalize_provider_identifier(prefix) == provider:
        return admit_remote_model_id(remainder), True
    return admitted_key, False


def _maximum_output_tokens(record: Mapping[object, object]) -> int | None:
    raw_value = record.get("max_output_tokens")
    if raw_value is None:
        return None
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value <= 0:
        raise ValueError("maximum output tokens must be a positive integer")
    return raw_value


def _optional_nonnegative_number(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("catalog costs must be numbers")
    admitted = float(value)
    if not math.isfinite(admitted) or admitted < 0:
        raise ValueError("catalog costs must be finite and nonnegative")
    return admitted


def _admit_modalities(value: object) -> tuple[CatalogModality, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("catalog modalities must be a nonempty list")
    admitted: set[CatalogModality] = set()
    for item in value:
        if not isinstance(item, str) or item not in _KNOWN_MODALITIES:
            raise ValueError("catalog modality is unsupported")
        admitted.add(cast(CatalogModality, item))
    return tuple(sorted(admitted))


def _is_deprecated(record: Mapping[object, object], *, as_of: date) -> bool:
    explicit = record.get("deprecated")
    if explicit is not None and not isinstance(explicit, bool):
        raise ValueError("deprecated must be a boolean")
    raw_date = record.get("deprecation_date")
    if raw_date is None:
        deprecation_date = None
    elif isinstance(raw_date, str):
        deprecation_date = date.fromisoformat(raw_date)
    else:
        raise ValueError("deprecation date must be an ISO date")
    return explicit is True or (
        deprecation_date is not None and deprecation_date <= as_of
    )


__all__ = [
    "CatalogCostEstimates",
    "CatalogCostUnit",
    "CatalogModel",
    "CatalogModality",
    "CatalogSource",
    "LiteLlmCatalogSnapshot",
    "build_litellm_catalog_snapshot",
    "litellm_catalog_snapshot",
]
