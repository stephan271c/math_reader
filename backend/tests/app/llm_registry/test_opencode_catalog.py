from __future__ import annotations

import asyncio
import httpx
import pytest

from app.llm_registry.contracts import ApiKeySecret, DiscoveryCredential
from app.llm_registry.discovery import OpenCodeDiscoveryAdapter
from app.llm_registry.opencode_catalog import (
    MODELS_DEV_CATALOG_URL,
    OpenCodeCatalog,
    project_opencode_catalog,
)


def _catalog_payload() -> dict[str, object]:
    return {
        "opencode": {
            "id": "opencode",
            "name": "OpenCode Zen",
            "api": "https://opencode.ai/zen/v1",
            "npm": "@ai-sdk/openai-compatible",
            "models": {
                "muse-spark-1.2-contributor-free": {
                    "id": "muse-spark-1.2-contributor-free",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "reasoning": True,
                    "reasoning_options": [
                        {
                            "type": "effort",
                            "values": ["minimal", "low", "medium", "high", "xhigh"],
                        }
                    ],
                },
                "chat-model": {"id": "chat-model"},
                "claude-model": {
                    "id": "claude-model",
                    "provider": {"npm": "@ai-sdk/anthropic"},
                },
                "catalog-only": {"id": "catalog-only"},
            },
        }
    }


def test_catalog_projects_exact_ids_and_rejects_unsupported_adapters() -> None:
    snapshot = project_opencode_catalog(_catalog_payload())

    assert dict(snapshot.protocols_by_model_id) == {
        "muse-spark-1.2-contributor-free": "responses",
        "chat-model": "chat_completions",
        "catalog-only": "chat_completions",
    }
    assert snapshot.unsupported_model_ids == {"claude-model"}
    muse = snapshot.capabilities_by_model_id["muse-spark-1.2-contributor-free"]
    assert muse.supported_protocols == ("responses",)
    assert muse.preferred_protocol == "responses"
    assert muse.reasoning_control is not None
    assert muse.reasoning_control.kind == "effort"
    assert muse.reasoning_control.options == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert muse.reasoning_control.default == "medium"
    assert muse.sources[0].kind == "models_dev"
    assert muse.sources[0].revision == snapshot.revision


def test_catalog_revision_uses_only_the_normalized_capability_projection() -> None:
    original = _catalog_payload()
    decorated = _catalog_payload()
    decorated["ignored"] = {"credentials": "not projected"}
    decorated["opencode"]["models"]["chat-model"]["description"] = "ignored"  # type: ignore[index]

    first = project_opencode_catalog(original)
    second = project_opencode_catalog(decorated)

    assert second.revision == first.revision
    assert (
        second.capabilities_by_model_id["chat-model"].revision
        == first.capabilities_by_model_id["chat-model"].revision
    )


@pytest.mark.parametrize(
    "reasoning_options",
    [
        pytest.param(
            [{"type": "effort", "values": ["low", "low"]}],
            id="duplicate-values",
        ),
        pytest.param(
            [{"type": "effort", "values": ["default", "high"]}],
            id="provider-default",
        ),
        pytest.param(
            [
                {"type": "effort", "values": ["low", "high"]},
                {"type": "effort", "values": ["medium", "high"]},
            ],
            id="multiple-effort-controls",
        ),
        pytest.param([{"type": "effort", "values": []}], id="empty-values"),
        pytest.param("high", id="not-a-list"),
    ],
)
def test_invalid_reasoning_metadata_does_not_discard_valid_adapter_evidence(
    reasoning_options: object,
) -> None:
    payload = _catalog_payload()
    muse = payload["opencode"]["models"][  # type: ignore[index]
        "muse-spark-1.2-contributor-free"
    ]
    muse["reasoning_options"] = reasoning_options

    snapshot = project_opencode_catalog(payload)
    capabilities = snapshot.capabilities_by_model_id["muse-spark-1.2-contributor-free"]

    assert capabilities.preferred_protocol == "responses"
    assert capabilities.reasoning_control is None


def test_unknown_reasoning_option_types_are_ignored() -> None:
    payload = _catalog_payload()
    muse = payload["opencode"]["models"][  # type: ignore[index]
        "muse-spark-1.2-contributor-free"
    ]
    muse["reasoning_options"].insert(  # type: ignore[union-attr]
        0,
        {"type": "budget", "values": [1024]},
    )

    capabilities = project_opencode_catalog(payload).capabilities_by_model_id[
        "muse-spark-1.2-contributor-free"
    ]

    assert capabilities.reasoning_control is not None
    assert capabilities.reasoning_control.options == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )


def test_toggle_reasoning_metadata_projects_the_shared_toggle_control() -> None:
    payload = _catalog_payload()
    chat_model = payload["opencode"]["models"]["chat-model"]  # type: ignore[index]
    chat_model["reasoning"] = True
    chat_model["reasoning_options"] = [{"type": "toggle"}]

    control = (
        project_opencode_catalog(payload)
        .capabilities_by_model_id["chat-model"]
        .reasoning_control
    )

    assert control is not None
    assert control.kind == "toggle"
    assert control.options == ("none", "default")
    assert control.default == "default"


def test_malformed_model_adapter_metadata_does_not_invent_default_evidence() -> None:
    payload = _catalog_payload()
    payload["opencode"]["models"]["chat-model"]["provider"] = {"npm": 42}  # type: ignore[index]

    snapshot = project_opencode_catalog(payload)

    assert "chat-model" not in snapshot.capabilities_by_model_id
    assert "chat-model" not in snapshot.unsupported_model_ids


def test_catalog_rejects_mismatched_nested_model_identity() -> None:
    payload = _catalog_payload()
    payload["opencode"]["models"]["chat-model"]["id"] = "other"  # type: ignore[index]

    with pytest.raises(ValueError, match="mismatched"):
        project_opencode_catalog(payload)


@pytest.mark.asyncio
async def test_catalog_revalidates_with_etag_and_reuses_not_modified_snapshot() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=_catalog_payload(),
                headers={"etag": '"catalog-v1"'},
            )
        return httpx.Response(304)

    catalog = OpenCodeCatalog()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await catalog.snapshot(client=client)
        not_modified = await catalog.snapshot(client=client)

    assert not_modified is first
    assert str(requests[0].url) == MODELS_DEV_CATALOG_URL
    assert requests[1].headers["if-none-match"] == '"catalog-v1"'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "etag_header",
    [pytest.param(None, id="missing"), pytest.param("", id="empty")],
)
async def test_catalog_rejects_unconditional_not_modified_and_can_refresh(
    etag_header: str | None,
) -> None:
    requests: list[httpx.Request] = []
    replacement_payload = _catalog_payload()
    replacement_payload["opencode"]["models"] = {  # type: ignore[index]
        "replacement-chat": {"id": "replacement-chat"}
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=_catalog_payload(),
                headers={} if etag_header is None else {"etag": etag_header},
            )
        if len(requests) == 2:
            return httpx.Response(304)
        if len(requests) == 3:
            return httpx.Response(
                200,
                json=replacement_payload,
                headers={"etag": '"catalog-v2"'},
            )
        return httpx.Response(304)

    catalog = OpenCodeCatalog()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await catalog.snapshot(client=client)
        with pytest.raises(ValueError, match="304 without a conditional"):
            await catalog.snapshot(client=client)
        replacement = await catalog.snapshot(client=client)
        revalidated = await catalog.snapshot(client=client)

    assert "chat-model" in first.protocols_by_model_id
    assert dict(replacement.protocols_by_model_id) == {
        "replacement-chat": "chat_completions"
    }
    assert revalidated is replacement
    assert "if-none-match" not in requests[1].headers
    assert "if-none-match" not in requests[2].headers
    assert requests[3].headers["if-none-match"] == '"catalog-v2"'


@pytest.mark.parametrize(
    ("failed_response", "expected_exception"),
    [
        pytest.param(httpx.Response(503), httpx.HTTPStatusError, id="http-status"),
        pytest.param(
            httpx.Response(200, content=b"{"),
            ValueError,
            id="malformed-json",
        ),
    ],
)
@pytest.mark.asyncio
async def test_catalog_revalidation_failure_does_not_return_stale_snapshot(
    failed_response: httpx.Response,
    expected_exception: type[Exception],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=_catalog_payload(),
                headers={"etag": '"catalog-v1"'},
            )
        if len(requests) == 2:
            return failed_response
        return httpx.Response(304)

    catalog = OpenCodeCatalog()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await catalog.snapshot(client=client)
        with pytest.raises(expected_exception):
            await catalog.snapshot(client=client)
        revalidated = await catalog.snapshot(client=client)

    assert revalidated is first
    assert requests[1].headers["if-none-match"] == '"catalog-v1"'
    assert requests[2].headers["if-none-match"] == '"catalog-v1"'


@pytest.mark.asyncio
async def test_catalog_rejects_not_modified_without_cached_snapshot() -> None:
    request: httpx.Request | None = None

    def handler(received: httpx.Request) -> httpx.Response:
        nonlocal request
        request = received
        return httpx.Response(304)

    catalog = OpenCodeCatalog()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="304 without a conditional"):
            await catalog.snapshot(client=client)

    assert request is not None
    assert "if-none-match" not in request.headers


@pytest.mark.asyncio
async def test_catalog_serializes_concurrent_revalidation() -> None:
    requests: list[httpx.Request] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            first_started.set()
            await release_first.wait()
            return httpx.Response(
                200,
                json=_catalog_payload(),
                headers={"etag": '"catalog-v1"'},
            )
        return httpx.Response(304)

    catalog = OpenCodeCatalog()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = asyncio.create_task(catalog.snapshot(client=client))
        await first_started.wait()
        second = asyncio.create_task(catalog.snapshot(client=client))
        await asyncio.sleep(0)
        assert len(requests) == 1
        release_first.set()
        first_snapshot, second_snapshot = await asyncio.gather(first, second)

    assert second_snapshot is first_snapshot
    assert requests[1].headers["if-none-match"] == '"catalog-v1"'


@pytest.mark.asyncio
async def test_discovery_preserves_live_membership_with_sparse_catalog_routes() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "models.dev":
            return httpx.Response(200, json=_catalog_payload())
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "muse-spark-1.2-contributor-free"},
                    {"id": "chat-model", "api_protocol": "responses"},
                    {"id": "claude-model", "api_protocol": "responses"},
                    {"id": "live-unknown"},
                ]
            },
        )

    adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await adapter.discover(
            DiscoveryCredential(
                provider_slug="opencode",
                base_url="https://custom-gateway.example/api/v1",
                api_key=ApiKeySecret("secret"),
            ),
            client=client,
        )

    assert [
        (model.remote_model_id, model.published_api_protocol) for model in models
    ] == [
        ("chat-model", "responses"),
        ("claude-model", None),
        ("live-unknown", None),
        ("muse-spark-1.2-contributor-free", None),
    ]
    chat_model = next(
        model for model in models if model.remote_model_id == "chat-model"
    )
    unsupported_model = next(
        model for model in models if model.remote_model_id == "claude-model"
    )
    assert chat_model.published_capabilities is not None
    assert chat_model.published_capabilities.preferred_protocol == "chat_completions"
    assert unsupported_model.published_capabilities is None
    assert unsupported_model.published_capabilities_unsupported is True
    assert (
        next(
            model for model in models if model.remote_model_id == "live-unknown"
        ).published_capabilities_unsupported
        is False
    )
    gateway_request = next(
        request for request in requests if request.url.host == "custom-gateway.example"
    )
    metadata_request = next(
        request for request in requests if request.url.host == "models.dev"
    )
    assert str(gateway_request.url) == "https://custom-gateway.example/api/v1/models"
    assert gateway_request.headers["authorization"] == "Bearer secret"
    assert "authorization" not in metadata_request.headers


@pytest.mark.asyncio
async def test_discovery_preserves_live_membership_when_models_dev_fails() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "models.dev":
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={"data": [{"id": "muse"}, {"id": "zen-chat"}]},
        )

    adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await adapter.discover(
            DiscoveryCredential(
                provider_slug="opencode",
                base_url="https://custom-gateway.example/api/v1",
                api_key=ApiKeySecret("secret"),
            ),
            client=client,
        )

    assert [model.remote_model_id for model in models] == ["muse", "zen-chat"]
    assert all(model.published_capabilities is None for model in models)
    assert all(not model.published_capabilities_unsupported for model in models)
