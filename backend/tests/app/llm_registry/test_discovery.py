from __future__ import annotations

import httpx
import pytest

from app.llm_registry.contracts import ApiKeySecret, DiscoveryCredential
from app.llm_registry.discovery import (
    AnthropicDiscoveryAdapter,
    OpenAICompatibleDiscoveryAdapter,
    discovery_adapter,
)


def _credential(provider_slug: str = "openai-compatible") -> DiscoveryCredential:
    return DiscoveryCredential(
        provider_slug=provider_slug,
        base_url="https://provider.example/v1",
        api_key=ApiKeySecret("secret"),
    )


@pytest.mark.asyncio
async def test_sparse_catalog_ignores_unknown_and_malformed_optional_fields() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "glm-new",
                        "object": "model",
                        "created": 123,
                        "owned_by": "zai",
                        "name": {"malformed": True},
                        "capabilities": "not-an-object",
                        "supported_parameters": ["reasoning_effort", 7],
                        "api_protocol": {"malformed": True},
                        "unknown_provider_fact": {"ignored": True},
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await OpenAICompatibleDiscoveryAdapter().discover(
            _credential("zai"), client=client
        )

    assert len(models) == 1
    assert models[0].remote_model_id == "glm-new"
    assert models[0].display_name == "glm-new"
    assert models[0].provider_reasoning_hints == {}
    assert models[0].published_api_protocol is None


@pytest.mark.asyncio
async def test_exact_remote_protocol_fact_is_preserved() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"id": "response-model", "api_protocol": "responses"}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await OpenAICompatibleDiscoveryAdapter().discover(
            _credential(), client=client
        )

    assert models[0].published_api_protocol == "responses"


@pytest.mark.asyncio
async def test_zai_discovery_preserves_the_complete_remote_catalog() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "glm-4.5"},
                    {"id": "glm-4.5-air"},
                    {"id": "glm-4.7"},
                    {"id": "glm-5"},
                    {"id": "glm-5-turbo"},
                    {"id": "glm-5.1"},
                    {"id": "glm-5.2"},
                    {"id": "glm-5.3"},
                    {"id": "glm-5.3-flash"},
                ]
            },
        )

    credential = DiscoveryCredential(
        provider_slug="zai",
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key=ApiKeySecret("secret"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await discovery_adapter("zai").discover(credential, client=client)

    assert [model.remote_model_id for model in models] == [
        "glm-4.5",
        "glm-4.5-air",
        "glm-4.7",
        "glm-5",
        "glm-5-turbo",
        "glm-5.1",
        "glm-5.2",
        "glm-5.3",
        "glm-5.3-flash",
    ]


@pytest.mark.asyncio
async def test_anthropic_discovery_publishes_union_after_all_pages_succeed() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("after_id") is None:
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "model-a"}],
                    "has_more": True,
                    "last_id": "model-a",
                },
            )
        assert request.url.params["after_id"] == "model-a"
        return httpx.Response(
            200,
            json={"data": [{"id": "model-b"}], "has_more": False},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await AnthropicDiscoveryAdapter().discover(
            _credential("anthropic"), client=client
        )

    assert [model.remote_model_id for model in models] == ["model-a", "model-b"]
    assert [request.url.params.get("after_id") for request in requests] == [
        None,
        "model-a",
    ]


@pytest.mark.asyncio
async def test_anthropic_discovery_rejects_incomplete_pagination() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"id": "model-a"}], "has_more": True},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="incomplete model pagination"):
            await AnthropicDiscoveryAdapter().discover(
                _credential("anthropic"), client=client
            )


@pytest.mark.asyncio
async def test_anthropic_discovery_requires_completion_marker() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "model-a"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="invalid model catalog"):
            await AnthropicDiscoveryAdapter().discover(
                _credential("anthropic"), client=client
            )


@pytest.mark.asyncio
async def test_anthropic_discovery_fails_if_a_later_page_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("after_id") is None:
            return httpx.Response(
                200,
                json={
                    "data": [{"id": "model-a"}],
                    "has_more": True,
                    "last_id": "model-a",
                },
            )
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await AnthropicDiscoveryAdapter().discover(
                _credential("anthropic"), client=client
            )
