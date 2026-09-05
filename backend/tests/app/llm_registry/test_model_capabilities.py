from __future__ import annotations

import pytest

from app.llm_registry.contracts import normalize_invocation_base_url
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    build_model_capabilities,
    connection_capability_identity,
    decode_model_capabilities,
    encode_model_capabilities,
    manual_capability_source_revision,
    resolve_current_model_capabilities,
    stable_capability_source_revision,
    validated_manual_capabilities,
)
from app.llm_registry.reasoning_capabilities import ModelReasoningControl


def _dual_protocol_capabilities():
    return build_model_capabilities(
        supported_protocols=("responses", "chat_completions"),
        preferred_protocol="responses",
        reasoning_control=ModelReasoningControl(
            kind="effort",
            options=("minimal", "low", "medium", "high", "xhigh"),
            default="medium",
        ),
        sources=(
            CapabilitySourceRef("litellm", "litellm-1.2.3"),
            CapabilitySourceRef("models_dev", "models-dev-v1:abc"),
        ),
    )


def test_capabilities_round_trip_with_canonical_protocol_and_source_order() -> None:
    capabilities = _dual_protocol_capabilities()

    assert capabilities.supported_protocols == ("chat_completions", "responses")
    assert [source.kind for source in capabilities.sources] == [
        "models_dev",
        "litellm",
    ]
    assert decode_model_capabilities(encode_model_capabilities(capabilities)) == (
        capabilities
    )


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param(
            lambda stored: stored.update(schema_version=2),
            id="stale-schema",
        ),
        pytest.param(
            lambda stored: stored.update(revision="capability-v1:tampered"),
            id="tampered-revision",
        ),
        pytest.param(
            lambda stored: stored.update(preferred_protocol="chat_completions"),
            id="mixed-preference",
        ),
        pytest.param(
            lambda stored: stored.update(supported_protocols=["responses"]),
            id="mixed-support",
        ),
        pytest.param(
            lambda stored: stored["sources"][0].update(kind="runtime_correction"),
            id="removed-runtime-correction-source",
        ),
    ],
)
def test_capability_decoder_rejects_stale_or_internally_mixed_cache(
    mutation,
) -> None:
    stored = encode_model_capabilities(_dual_protocol_capabilities())
    mutation(stored)

    with pytest.raises(ValueError, match="capabilit"):
        decode_model_capabilities(stored)


def test_capability_source_revision_is_stable_for_mapping_order() -> None:
    first = stable_capability_source_revision(
        "source-v1",
        {"model": "muse", "options": ["low", "high"]},
    )
    second = stable_capability_source_revision(
        "source-v1",
        {"options": ["low", "high"], "model": "muse"},
    )

    assert first == second


def test_connection_identity_is_stable_secret_safe_and_exact() -> None:
    first = connection_capability_identity(
        provider_slug="openai",
        effective_base_url="https://first.example/v1",
        credential_ciphertext="sealed-secret-a",
    )

    assert first == connection_capability_identity(
        provider_slug="openai",
        effective_base_url="https://first.example/v1/",
        credential_ciphertext="sealed-secret-a",
    )
    assert first == stable_capability_source_revision(
        "connection-v1",
        {
            "provider_slug": "openai",
            "effective_base_url": "https://first.example/v1",
            "credential_ciphertext": "sealed-secret-a",
        },
    )
    assert first != connection_capability_identity(
        provider_slug="openai",
        effective_base_url="https://second.example/v1",
        credential_ciphertext="sealed-secret-a",
    )
    assert first != connection_capability_identity(
        provider_slug="openai",
        effective_base_url="https://first.example/v1",
        credential_ciphertext="sealed-secret-b",
    )
    assert "sealed-secret" not in first


@pytest.mark.parametrize(
    "changed_url",
    [
        "http://first.example/v1",
        "https://second.example/v1",
        "https://first.example:8443/v1",
        "https://first.example/v2",
    ],
)
def test_connection_identity_changes_for_meaningful_endpoint_changes(
    changed_url: str,
) -> None:
    original = connection_capability_identity(
        provider_slug="openai",
        effective_base_url="https://first.example/v1",
        credential_ciphertext="sealed-secret",
    )

    assert original != connection_capability_identity(
        provider_slug="openai",
        effective_base_url=changed_url,
        credential_ciphertext="sealed-secret",
    )


def test_invocation_base_url_uses_one_trailing_slash_normalization() -> None:
    assert (
        normalize_invocation_base_url(" https://provider.example/v1/// ")
        == "https://provider.example/v1"
    )
    assert normalize_invocation_base_url(None) is None


def test_capabilities_require_preferred_protocol_to_be_supported() -> None:
    with pytest.raises(ValueError, match="Preferred protocol"):
        build_model_capabilities(
            supported_protocols=("chat_completions",),
            preferred_protocol="responses",
            reasoning_control=None,
            sources=(CapabilitySourceRef("provisional_fallback", "chat-fallback-v1"),),
        )


def test_current_resolver_prefers_valid_manual_authority_over_live_guess() -> None:
    connection_identity = "connection-v1:current"
    manual = build_model_capabilities(
        supported_protocols=("responses",),
        preferred_protocol="responses",
        reasoning_control=None,
        sources=(
            CapabilitySourceRef(
                "manual_validation",
                manual_capability_source_revision(
                    provider_slug="openai-compatible",
                    remote_model_id="manual-model",
                    protocol="responses",
                    connection_identity=connection_identity,
                ),
            ),
        ),
    )
    live = build_model_capabilities(
        supported_protocols=("chat_completions",),
        preferred_protocol="chat_completions",
        reasoning_control=None,
        sources=(CapabilitySourceRef("provisional_fallback", "chat-fallback-v1"),),
    )

    validated = validated_manual_capabilities(
        manual,
        provider_slug="openai-compatible",
        remote_model_id="manual-model",
        connection_identity=connection_identity,
    )

    assert (
        resolve_current_model_capabilities(
            manual=validated,
            discovered=live,
        )
        == manual
    )
    assert (
        validated_manual_capabilities(
            manual,
            provider_slug="openai-compatible",
            remote_model_id="manual-model",
            connection_identity="connection-v1:replacement",
        )
        is None
    )


def test_current_resolver_uses_one_order_and_retains_positive_support() -> None:
    live = build_model_capabilities(
        supported_protocols=("responses",),
        preferred_protocol="responses",
        reasoning_control=None,
        sources=(CapabilitySourceRef("remote", "live-v1"),),
    )
    policy = build_model_capabilities(
        supported_protocols=("chat_completions",),
        preferred_protocol="chat_completions",
        reasoning_control=None,
        sources=(CapabilitySourceRef("provider_policy", "policy-v1"),),
    )
    provisional = build_model_capabilities(
        supported_protocols=("chat_completions",),
        preferred_protocol="chat_completions",
        reasoning_control=None,
        sources=(CapabilitySourceRef("provisional_fallback", "fallback-v1"),),
    )

    resolved = resolve_current_model_capabilities(
        discovered=live,
        provider_policy=policy,
        provisional=provisional,
    )

    assert resolved is not None
    assert resolved.preferred_protocol == "responses"
    assert resolved.supported_protocols == ("chat_completions", "responses")
    assert [source.kind for source in resolved.sources] == [
        "remote",
        "provider_policy",
        "provisional_fallback",
    ]
