from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx
import pytest

from app.llm_registry.contracts import ApiKeySecret, DiscoveredModel, ProviderModelRef
from app.llm_registry.litellm_catalog import build_litellm_catalog_snapshot
from app.llm_registry.protocol_resolution import (
    ProtocolResolutionError,
    UnsupportedModelProtocolError,
    resolve_model_api_protocol,
)
from app.llm_registry.discovery_overlay import (
    DiscoveredModelAdmission,
    DiscoveryObservation,
    authoritative_live_model_ids,
    current_discovery_observation,
    decode_discovery_overlay,
    encode_discovery_overlay,
)
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    build_model_capabilities,
)
from app.llm_registry.provider_catalog import provider_descriptor
from app.llm_registry.opencode_catalog import project_opencode_catalog
from app.llm_registry.route_authority import LlmTaskRouter, _EnvironmentRoute
from app.llm_registry.service import LlmRegistryService


async def _resolve(
    handler,
    *,
    provider_slug: str = "openai-compatible",
    catalog_protocol=None,
):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await resolve_model_api_protocol(
            provider_slug=provider_slug,
            remote_model_id="unknown-model",
            base_url="https://compatible.example/v1",
            api_key=ApiKeySecret("secret"),
            client=client,
            catalog_protocol=catalog_protocol,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
async def test_catalog_protocol_is_authoritative_without_validation(
    protocol: str,
) -> None:
    def reject_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("catalog models must not be probed")

    assert await _resolve(reject_request, catalog_protocol=protocol) == protocol


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected"),
    [("chat", "chat_completions"), ("responses", "responses")],
)
async def test_litellm_public_mode_resolves_without_validation(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected: str,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.protocol_resolution._get_litellm_model_info",
        lambda **_kwargs: {"mode": mode},
    )

    def reject_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("LiteLLM metadata models must not be probed")

    assert await _resolve(reject_request, provider_slug="openai") == expected


@pytest.mark.asyncio
async def test_unexpected_litellm_metadata_failure_is_not_treated_as_unmapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_metadata(**_kwargs: object) -> dict[str, object]:
        raise RuntimeError("corrupt metadata sentinel")

    monkeypatch.setattr(
        "app.llm_registry.protocol_resolution._get_litellm_model_info",
        fail_metadata,
    )

    with pytest.raises(ProtocolResolutionError, match="metadata could not be read"):
        await _resolve(lambda _request: httpx.Response(200), provider_slug="openai")


@pytest.mark.asyncio
async def test_published_non_generation_mode_is_rejected_without_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.protocol_resolution._get_litellm_model_info",
        lambda **_kwargs: {"mode": "embedding"},
    )

    def reject_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("non-generation models must not be probed")

    with pytest.raises(UnsupportedModelProtocolError, match="embedding"):
        await _resolve(reject_request, provider_slug="openai")


@pytest.mark.asyncio
async def test_discovery_preserves_non_generation_membership_without_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot(
            {
                "openai/embedding-model": {
                    "litellm_provider": "openai",
                    "mode": "embedding",
                }
            },
            revision="test",
        ),
    )

    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "openai",
        (
            DiscoveredModel("chat-model", "Chat"),
            DiscoveredModel(
                "embedding-model",
                "Embedding",
            ),
        ),
    )

    assert [model.remote_model_id for model in prepared.membership] == [
        "chat-model",
        "embedding-model",
    ]
    assert [
        (item.model.remote_model_id, item.api_protocol)
        for item in prepared.capabilities
    ] == [("chat-model", "chat_completions")]
    assert prepared.unsupported_model_ids == {"embedding-model"}


@pytest.mark.asyncio
async def test_discovery_preserves_marker_filtered_model_as_unsupported_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote_model_id = "meta-llama/llama-prompt-guard-2-86m"
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot(
            {
                f"groq/{remote_model_id}": {
                    "litellm_provider": "groq",
                    "mode": "chat",
                }
            },
            revision="test",
        ),
    )

    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "groq",
        (DiscoveredModel(remote_model_id, "Prompt Guard"),),
    )

    assert prepared.membership == (DiscoveredModel(remote_model_id, "Prompt Guard"),)
    assert prepared.capabilities == ()
    assert prepared.unsupported_model_ids == {remote_model_id}


def test_v1_discovery_overlay_is_ignored_until_safe_refresh() -> None:
    assert (
        decode_discovery_overlay(
            {
                "schema_version": 1,
                "models": [
                    {
                        "remote_model_id": "legacy",
                        "display_name": "Legacy",
                        "execution_facts": {
                            "schema_version": 1,
                            "reasoning_control": None,
                        },
                    }
                ],
            }
        )
        == ()
    )


@pytest.mark.parametrize("schema_version", [2, 3])
def test_legacy_complete_overlay_preserves_membership_only(
    schema_version: int,
) -> None:
    model = {
        "remote_model_id": "legacy-live",
        "display_name": "Legacy Live",
        "api_protocol": "stale-protocol",
        "execution_facts": {"stale": True},
    }
    if schema_version == 3:
        model["api_protocol_is_provisional"] = False
    stored = {"schema_version": schema_version, "models": [model]}

    observation = current_discovery_observation(stored)

    assert observation is not None
    assert [item.remote_model_id for item in observation.membership] == ["legacy-live"]
    assert observation.capabilities == ()
    assert decode_discovery_overlay(stored) == ()
    assert authoritative_live_model_ids(
        provider_descriptor("openai"), stored
    ) == frozenset({"legacy-live"})


def test_discovery_overlay_round_trips_provisional_protocol_authority() -> None:
    prepared = (
        DiscoveredModelAdmission(
            model=DiscoveredModel("sparse-model", "sparse-model"),
            capabilities=build_model_capabilities(
                supported_protocols=("chat_completions",),
                preferred_protocol="chat_completions",
                reasoning_control=None,
                sources=(
                    CapabilitySourceRef("provisional_fallback", "chat-fallback-v1"),
                ),
            ),
        ),
    )

    observation = DiscoveryObservation(
        membership=tuple(admission.model for admission in prepared),
        capabilities=prepared,
    )
    encoded = encode_discovery_overlay(observation)

    assert encoded["schema_version"] == 5
    assert decode_discovery_overlay(encoded) == prepared
    assert current_discovery_observation(encoded) == observation


def test_discovery_overlay_round_trips_explicit_unsupported_membership() -> None:
    supported = DiscoveredModel("chat-model", "Chat model")
    unsupported = DiscoveredModel("embedding-model", "Embedding model")
    admission = DiscoveredModelAdmission(
        model=supported,
        capabilities=build_model_capabilities(
            supported_protocols=("chat_completions",),
            preferred_protocol="chat_completions",
            reasoning_control=None,
            sources=(CapabilitySourceRef("litellm", "test"),),
        ),
    )
    observation = DiscoveryObservation(
        membership=(supported, unsupported),
        capabilities=(admission,),
        unsupported_model_ids=frozenset({"embedding-model"}),
        refreshed_at=datetime(2026, 9, 2, 12, 30, tzinfo=timezone.utc),
    )

    encoded = encode_discovery_overlay(observation)

    assert encoded["unsupported_model_ids"] == ["embedding-model"]
    assert encoded["refreshed_at"] == "2026-09-02T12:30:00+00:00"
    assert current_discovery_observation(encoded) == observation


def test_legacy_v5_observation_decodes_without_explicit_negatives() -> None:
    observation = current_discovery_observation(
        {
            "schema_version": 5,
            "membership": [{"remote_model_id": "known-model", "display_name": "Known"}],
            "capabilities": [],
        }
    )

    assert observation == DiscoveryObservation(
        membership=(DiscoveredModel("known-model", "Known"),),
        capabilities=(),
    )


def test_current_empty_overlay_is_authoritative_only_for_nonmanual_providers() -> None:
    empty = DiscoveryObservation((), ())
    empty_observation = encode_discovery_overlay(empty)

    assert current_discovery_observation(None) is None
    assert current_discovery_observation(empty_observation) == empty
    assert authoritative_live_model_ids(provider_descriptor("openai"), None) is None
    assert (
        authoritative_live_model_ids(provider_descriptor("openai"), empty_observation)
        == frozenset()
    )
    assert (
        authoritative_live_model_ids(
            provider_descriptor("openai-compatible"), empty_observation
        )
        is None
    )


@pytest.mark.asyncio
async def test_sparse_zai_discovery_is_prepared_as_provisional_chat_without_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot({}, revision="test"),
    )

    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "zai",
        (DiscoveredModel("glm-new", "glm-new"),),
    )

    assert prepared.capabilities[0].api_protocol == "chat_completions"
    assert prepared.capabilities[0].api_protocol_is_provisional is True


@pytest.mark.asyncio
async def test_explicitly_unsupported_discovery_stays_membership_only_without_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot({}, revision="test"),
    )

    service = LlmRegistryService(None)  # type: ignore[arg-type]
    member = DiscoveredModel(
        "unsupported-model",
        "Unsupported model",
        published_capabilities_unsupported=True,
    )
    prepared = service._prepare_discovered_models(
        "openai-compatible",
        (member,),
    )

    assert prepared.membership == (
        DiscoveredModel("unsupported-model", "Unsupported model"),
    )
    assert prepared.capabilities == ()
    assert prepared.unsupported_model_ids == {"unsupported-model"}


@pytest.mark.asyncio
async def test_rowless_opencode_explicit_unsupported_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = project_opencode_catalog(
        {
            "opencode": {
                "id": "opencode",
                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "unsupported-model": {
                        "id": "unsupported-model",
                        "provider": {"npm": "@ai-sdk/anthropic"},
                    }
                },
            }
        }
    )

    async def catalog_snapshot(**_kwargs: object):
        return snapshot

    monkeypatch.setattr(
        "app.llm_registry.route_authority.opencode_catalog_snapshot",
        catalog_snapshot,
    )

    capabilities = await LlmTaskRouter._environment_capabilities_or_none(
        _EnvironmentRoute(
            model_ref=ProviderModelRef("opencode", "unsupported-model"),
            reasoning_effort=None,
        )
    )

    assert capabilities is None


@pytest.mark.asyncio
async def test_saved_explicit_unsupported_precedes_live_enrichment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reject_catalog_lookup(**_kwargs: object):
        raise AssertionError("saved explicit negative must prevent live enrichment")

    monkeypatch.setattr(
        "app.llm_registry.route_authority.opencode_catalog_snapshot",
        reject_catalog_lookup,
    )
    model = DiscoveredModel("unsupported-model", "Unsupported model")
    observation = DiscoveryObservation(
        membership=(model,),
        capabilities=(),
        unsupported_model_ids=frozenset({model.remote_model_id}),
    )

    capabilities = await LlmTaskRouter._environment_capabilities_or_none(
        _EnvironmentRoute(
            model_ref=ProviderModelRef("opencode", model.remote_model_id),
            reasoning_effort=None,
        ),
        observation=observation,
    )

    assert capabilities is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remote_model_id", "mode"),
    [
        ("text-embedding-model", "embedding"),
        ("meta-llama/llama-prompt-guard-2-86m", "chat"),
    ],
)
async def test_bundled_unsupported_model_does_not_receive_provisional_capability(
    monkeypatch: pytest.MonkeyPatch,
    remote_model_id: str,
    mode: str,
) -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            f"groq/{remote_model_id}": {
                "litellm_provider": "groq",
                "mode": mode,
            }
        },
        revision="unsupported-test",
    )
    monkeypatch.setattr(
        "app.llm_registry.route_authority.litellm_catalog_snapshot",
        lambda: snapshot,
    )

    capabilities = await LlmTaskRouter._environment_capabilities_or_none(
        _EnvironmentRoute(
            model_ref=ProviderModelRef("groq", remote_model_id),
            reasoning_effort=None,
        )
    )

    assert capabilities is None


@pytest.mark.asyncio
async def test_rowless_environment_uses_policy_before_bundled_and_retains_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            "openrouter/environment-mixed-model": {
                "litellm_provider": "openrouter",
                "mode": "responses",
            }
        },
        revision="environment-mixed-test",
    )
    monkeypatch.setattr(
        "app.llm_registry.route_authority.litellm_catalog_snapshot",
        lambda: snapshot,
    )

    capabilities = await LlmTaskRouter._environment_capabilities_or_none(
        _EnvironmentRoute(
            model_ref=ProviderModelRef("openrouter", "environment-mixed-model"),
            reasoning_effort=None,
        )
    )

    assert capabilities is not None
    assert capabilities.preferred_protocol == "chat_completions"
    assert capabilities.supported_protocols == ("chat_completions", "responses")
    assert [source.kind for source in capabilities.sources] == [
        "provider_policy",
        "litellm",
    ]


@pytest.mark.asyncio
async def test_explicit_responses_discovery_fact_is_not_replaced_by_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot({}, revision="test"),
    )

    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "openai-compatible",
        (
            DiscoveredModel(
                "response-model",
                "response-model",
                published_api_protocol="responses",
            ),
        ),
    )

    assert prepared.capabilities[0].api_protocol == "responses"
    assert prepared.capabilities[0].api_protocol_is_provisional is False


@pytest.mark.asyncio
async def test_discovery_resolver_unions_published_responses_with_bundled_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot(
            {
                "openai/mixed-model": {
                    "litellm_provider": "openai",
                    "mode": "chat",
                }
            },
            revision="mixed-test",
        ),
    )
    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "openai",
        (
            DiscoveredModel(
                "mixed-model",
                "Mixed model",
                published_api_protocol="responses",
            ),
        ),
    )

    capabilities = prepared.capabilities[0].capabilities
    assert capabilities.preferred_protocol == "responses"
    assert capabilities.supported_protocols == ("chat_completions", "responses")
    assert [source.kind for source in capabilities.sources] == ["remote", "litellm"]


@pytest.mark.asyncio
async def test_discovery_resolver_prefers_policy_and_retains_bundled_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot(
            {
                "openrouter/policy-mixed-model": {
                    "litellm_provider": "openrouter",
                    "mode": "responses",
                }
            },
            revision="policy-mixed-test",
        ),
    )
    service = LlmRegistryService(None)  # type: ignore[arg-type]
    prepared = service._prepare_discovered_models(
        "openrouter",
        (DiscoveredModel("policy-mixed-model", "Policy mixed model"),),
    )

    capabilities = prepared.capabilities[0].capabilities
    assert capabilities.preferred_protocol == "chat_completions"
    assert capabilities.supported_protocols == ("chat_completions", "responses")
    assert [source.kind for source in capabilities.sources] == [
        "provider_policy",
        "litellm",
    ]


@pytest.mark.asyncio
async def test_openrouter_policy_selects_chat_without_model_name_or_validation() -> (
    None
):
    def reject_request(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("OpenRouter policy must not probe a model")

    assert await _resolve(reject_request, provider_slug="openrouter") == (
        "chat_completions"
    )


@pytest.mark.asyncio
async def test_unknown_compatible_chat_model_uses_provisional_fallback_without_probe() -> (
    None
):
    def reject_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"fallback must not probe {request.url}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reject_request)
    ) as client:
        assert (
            await resolve_model_api_protocol(
                provider_slug="openai-compatible",
                remote_model_id="unknown-model",
                base_url="https://compatible.example/v1",
                api_key=ApiKeySecret("secret"),
                client=client,
                bundled_protocol=None,
                allow_provisional_chat_fallback=True,
            )
            == "chat_completions"
        )


@pytest.mark.asyncio
async def test_unknown_zai_model_uses_provisional_chat_fallback_without_probe() -> None:
    def reject_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Z.ai fallback must not probe {request.url}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reject_request)
    ) as client:
        assert (
            await resolve_model_api_protocol(
                provider_slug="zai",
                remote_model_id="glm-new",
                base_url="https://api.z.ai/api/paas/v4",
                api_key=ApiKeySecret("secret"),
                client=client,
                bundled_protocol=None,
                allow_provisional_chat_fallback=True,
            )
            == "chat_completions"
        )


@pytest.mark.asyncio
async def test_provider_policy_precedes_bundled_protocol() -> None:
    def reject_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"published facts must not probe {request.url}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(reject_request)
    ) as client:
        assert (
            await resolve_model_api_protocol(
                provider_slug="openrouter",
                remote_model_id="provider/model",
                base_url="https://openrouter.ai/api/v1",
                api_key=ApiKeySecret("secret"),
                client=client,
                bundled_protocol="responses",
            )
            == "chat_completions"
        )


@pytest.mark.asyncio
async def test_explicit_endpoint_mismatch_allows_one_responses_validation() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "param": "model",
                        "message": (
                            "This model is only supported in /v1/responses, not "
                            "/v1/chat/completions."
                        ),
                    }
                },
            )
        return httpx.Response(200, json={"object": "response", "output": []})

    assert await _resolve(handler) == "responses"
    assert [request.url.path for request in requests] == [
        "/v1/chat/completions",
        "/v1/responses",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (404, {"error": {"message": "not found"}}),
        (401, {"error": {"message": "invalid key"}}),
        (429, {"error": {"message": "rate limited"}}),
        (503, {"error": {"message": "unavailable"}}),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "param": "input",
                    "message": "Use Responses instead of Chat Completions",
                }
            },
        ),
    ],
)
async def test_ambiguous_failures_do_not_probe_another_protocol(
    status_code: int,
    payload: dict[str, Any],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code, json=payload)

    with pytest.raises(ProtocolResolutionError, match="could not be verified"):
        await _resolve(handler)
    assert [request.url.path for request in requests] == ["/v1/chat/completions"]


@pytest.mark.asyncio
async def test_timeout_does_not_probe_another_protocol() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(httpx.ReadTimeout):
        await _resolve(handler)
    assert [request.url.path for request in requests] == ["/v1/chat/completions"]
