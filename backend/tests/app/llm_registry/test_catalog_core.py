from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import date

import pytest

from app.llm_registry.discovery import build_discovery_adapter_registry
from app.llm_registry.litellm_catalog import (
    build_litellm_catalog_snapshot,
    litellm_catalog_snapshot,
)
from app.llm_registry.provider_catalog import (
    PROVIDER_DESCRIPTORS,
    prioritized_model_ids_for_endpoint,
    provider_descriptor,
    provider_descriptors,
)


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "litellm_provider": "openrouter",
        "mode": "chat",
        "max_output_tokens": 32_768,
        "input_cost_per_token": 0.000_001,
        "output_cost_per_token": 0.000_003,
        "cache_read_input_token_cost": 0.000_000_1,
        "cache_creation_input_token_cost": 0.000_001_25,
        "supported_modalities": ["text", "image"],
        "supported_output_modalities": ["text"],
    }
    record.update(overrides)
    return record


def test_provider_registry_preserves_only_curated_key_based_providers() -> None:
    descriptors = provider_descriptors()

    assert tuple(item.slug for item in descriptors) == (
        "zai",
        "openai",
        "openai-compatible",
        "openrouter",
        "opencode",
        "anthropic",
        "deepseek",
        "xai",
        "groq",
        "mistral",
        "together_ai",
        "cerebras",
    )
    assert provider_descriptor("openrouter").litellm_provider == "openrouter"
    assert provider_descriptor("openrouter").catalog_strategy == "litellm"
    opencode = provider_descriptor("opencode")
    assert opencode.display_name == "OpenCode Zen"
    assert opencode.default_base_url is None
    assert opencode.litellm_provider is None
    assert opencode.catalog_strategy == "external"
    assert opencode.supports_live_discovery is True
    assert opencode.supports_manual_models is False
    assert tuple(field.kind for field in opencode.credential_fields) == (
        "base_url",
        "api_key",
    )
    assert opencode.credential_fields[0].required is True
    custom = provider_descriptor("openai-compatible")
    assert custom.litellm_provider is None
    assert custom.supports_manual_models is True
    assert tuple(field.kind for field in custom.credential_fields) == (
        "base_url",
        "api_key",
    )
    assert {field.kind for item in descriptors for field in item.credential_fields} == {
        "api_key",
        "base_url",
    }


def test_provider_registry_and_descriptors_are_immutable() -> None:
    with pytest.raises(TypeError):
        PROVIDER_DESCRIPTORS["other"] = provider_descriptor("openai")  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        provider_descriptor("openai").display_name = "Changed"  # type: ignore[misc]


def test_model_priorities_are_scoped_to_a_recognized_provider_endpoint() -> None:
    assert prioritized_model_ids_for_endpoint(
        "zai", "https://api.z.ai/api/coding/paas/v4/"
    ) == ("glm-5-turbo", "glm-5.3", "glm-5.3-flash")
    assert (
        prioritized_model_ids_for_endpoint("zai", "https://api.z.ai/api/paas/v4") == ()
    )


def test_live_discovery_descriptor_requires_static_adapter_registration() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"openai \(openai\)",
    ):
        build_discovery_adapter_registry((provider_descriptor("openai"),), {})


@pytest.mark.parametrize("litellm_provider", [None, "   "])
def test_litellm_catalog_descriptor_requires_provider_mapping(
    litellm_provider: str | None,
) -> None:
    with pytest.raises(
        ValueError,
        match="LiteLLM catalog providers require a nonblank LiteLLM provider mapping",
    ):
        replace(
            provider_descriptor("openai"),
            litellm_provider=litellm_provider,
        )


def test_manual_catalog_strategy_ignores_accidental_litellm_mapping() -> None:
    descriptor = replace(
        provider_descriptor("openai-compatible"),
        litellm_provider="openai",
    )

    snapshot = build_litellm_catalog_snapshot(
        {
            "gpt-test": {
                "litellm_provider": "openai",
                "mode": "chat",
            }
        },
        revision="test",
        descriptors={descriptor.slug: descriptor},
    )

    assert snapshot.models_for_provider(descriptor.slug) == ()


def test_production_descriptor_strategies_preserve_catalog_projection() -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            "gpt-test": {
                "litellm_provider": "openai",
                "mode": "responses",
            },
            "openrouter/remote-test": _record(),
        },
        revision="test",
        as_of=date(2026, 1, 1),
    )

    assert tuple(
        (model.remote_model_id, model.api_protocol)
        for model in snapshot.models_for_provider("openai")
    ) == (("gpt-test", "responses"),)
    assert tuple(
        model.remote_model_id for model in snapshot.models_for_provider("openrouter")
    ) == ("remote-test",)
    assert snapshot.models_for_provider("openai-compatible") == ()


def test_snapshot_normalizes_one_prefix_and_deduplicates_independent_of_order() -> None:
    prefixed = _record(max_output_tokens=1_024)
    unprefixed = _record(max_output_tokens=2_048)
    metadata = {
        "openrouter/openai/gpt-5": prefixed,
        "openai/gpt-5": unprefixed,
        "openrouter/openrouter/openai/gpt-5": _record(max_output_tokens=4_096),
    }

    first = build_litellm_catalog_snapshot(
        metadata,
        revision="test",
        as_of=date(2026, 1, 1),
    )
    second = build_litellm_catalog_snapshot(
        dict(reversed(tuple(metadata.items()))),
        revision="test",
        as_of=date(2026, 1, 1),
    )

    assert first.models_for_provider("openrouter") == second.models_for_provider(
        "openrouter"
    )
    assert tuple(
        (item.remote_model_id, item.maximum_output_tokens)
        for item in first.models_for_provider("openrouter")
    ) == (("openai/gpt-5", 2_048), ("openrouter/openai/gpt-5", 4_096))


def test_snapshot_projects_only_closed_catalog_metadata() -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            "openrouter/openai/gpt-5": _record(
                supports_reasoning=True,
                supports_function_calling=True,
                knowledge_cutoff="private sentinel",
            )
        },
        revision="litellm-test",
        as_of=date(2026, 1, 1),
    )

    model = snapshot.models_for_provider("openrouter")[0]
    assert model.provider_slug == "openrouter"
    assert model.remote_model_id == "openai/gpt-5"
    assert model.api_protocol == "chat_completions"
    assert model.maximum_output_tokens == 32_768
    assert model.costs.unit == "usd_per_token"
    assert model.costs.input == 0.000_001
    assert model.costs.output == 0.000_003
    assert model.costs.cache_read_input == 0.000_000_1
    assert model.costs.cache_creation_input == 0.000_001_25
    assert model.input_modalities == ("image", "text")
    assert model.output_modalities == ("text",)
    assert not hasattr(model, "supports_reasoning")
    assert not hasattr(model, "knowledge_cutoff")
    assert snapshot.source == "litellm"
    assert snapshot.revision == "litellm-test"


def test_snapshot_keeps_missing_limits_prices_and_modalities_unknown() -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            "gpt-test": {
                "litellm_provider": "openai",
                "mode": "responses",
                "max_tokens": 2_000_000,
            }
        },
        revision="test",
        as_of=date(2026, 1, 1),
    )

    model = snapshot.models_for_provider("openai")[0]
    assert model.api_protocol == "responses"
    assert model.maximum_output_tokens is None
    assert model.costs.input is None
    assert model.costs.output is None
    assert model.costs.cache_read_input is None
    assert model.costs.cache_creation_input is None
    assert model.input_modalities is None
    assert model.output_modalities is None


def test_snapshot_excludes_non_chat_non_text_deprecated_and_malformed_entries() -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            "openrouter/embed": _record(mode="embedding"),
            "openrouter/image-only": _record(
                supported_modalities=["image"],
                supported_output_modalities=["text"],
            ),
            "openrouter/audio-only": _record(
                supported_modalities=["text"],
                supported_output_modalities=["audio"],
            ),
            "openrouter/deprecated": _record(deprecation_date="2025-12-31"),
            "openrouter/future-deprecation": _record(deprecation_date="2027-01-01"),
            "openrouter/malformed": _record(max_output_tokens="many"),
            "openrouter/malformed-mode": _record(mode=[]),
            "openrouter/meta-llama/llama-prompt-guard-2-86m": _record(),
            "openrouter/openai/gpt-oss-safeguard-20b": _record(),
            "openrouter/valid": _record(),
            None: _record(),
        },
        revision="test",
        as_of=date(2026, 1, 1),
    )

    assert tuple(
        item.remote_model_id for item in snapshot.models_for_provider("openrouter")
    ) == ("future-deprecation", "valid")
    assert (
        snapshot.models_for_provider("openrouter", include_deprecated=True)[
            0
        ].remote_model_id
        == "deprecated"
    )
    assert (
        snapshot.find_model(
            "openrouter",
            "deprecated",
            include_deprecated=True,
        ).deprecated
        is True
    )


@pytest.mark.parametrize(
    "remote_model_id",
    [
        "meta-llama/llama-prompt-guard-2-86m",
        "meta-llama/llama-guard-4-12b",
        "openai/gpt-oss-safeguard-20b",
    ],
)
def test_marker_filtered_chat_models_are_explicitly_unsupported(
    remote_model_id: str,
) -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            f"openrouter/{remote_model_id}": _record(),
            "openrouter/normal-chat-model": _record(),
        },
        revision="test",
    )

    assert snapshot.find_model("openrouter", remote_model_id) is None
    assert snapshot.explicitly_unsupported("openrouter", remote_model_id)
    assert snapshot.find_model("openrouter", "normal-chat-model") is not None


@pytest.mark.parametrize("reverse", [False, True])
def test_explicitly_unsupported_alias_precedes_positive_alias(reverse: bool) -> None:
    records = (
        ("openrouter/alias-model", _record(mode="embedding")),
        ("alias-model", _record()),
    )
    metadata = dict(reversed(records) if reverse else records)

    snapshot = build_litellm_catalog_snapshot(metadata, revision="test")

    assert snapshot.find_model("openrouter", "alias-model") is None
    assert snapshot.explicitly_unsupported("openrouter", "alias-model")


def test_marker_identity_with_malformed_mode_remains_unknown() -> None:
    remote_model_id = "meta-llama/llama-guard-malformed"
    snapshot = build_litellm_catalog_snapshot(
        {f"openrouter/{remote_model_id}": _record(mode=[])},
        revision="test",
    )

    assert snapshot.find_model("openrouter", remote_model_id) is None
    assert not snapshot.explicitly_unsupported("openrouter", remote_model_id)


def test_snapshot_is_deeply_immutable_and_loaded_once_per_process() -> None:
    snapshot = build_litellm_catalog_snapshot({}, revision="test")
    with pytest.raises(TypeError):
        snapshot.models_by_provider["openai"] = ()  # type: ignore[index]

    loaded = litellm_catalog_snapshot()
    assert loaded is litellm_catalog_snapshot()
    assert loaded.models_for_provider("openai")
    guard_model_id = "meta-llama/llama-prompt-guard-2-22m"
    assert loaded.find_model("groq", guard_model_id) is None
    assert loaded.explicitly_unsupported("groq", guard_model_id)
