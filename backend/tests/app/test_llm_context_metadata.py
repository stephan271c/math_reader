from __future__ import annotations

import asyncio

import httpx
import pytest
from sqlalchemy import select

from app.llm_registry import model_context
from app.llm_registry.context_metadata import (
    MODEL_CONTEXT_METADATA_FETCH_TIMEOUT_SECONDS,
    build_litellm_metadata_http_client,
    fetch_remote_litellm_model_cost_map,
    reconcile_missing_model_context_limits,
)
from app.llm_registry.models import LlmModelContextPreference
from app.llm_registry.model_context import (
    MAX_CONTEXT_LIMIT_TOKENS,
    litellm_context_limit_tokens,
    publish_refreshed_litellm_model_cost,
)
from app.llm_registry.service import LlmRegistryService


async def _no_sleep(_delay: float) -> None:
    return None


def test_default_metadata_client_forces_ipv4(monkeypatch) -> None:
    captured: dict[str, object] = {}
    expected_client = object()

    def build_transport(*, local_address: str):
        captured["local_address"] = local_address
        return "transport"

    def build_client(*, transport, timeout: float):
        captured["transport"] = transport
        captured["timeout"] = timeout
        return expected_client

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", build_transport)
    monkeypatch.setattr(httpx, "AsyncClient", build_client)

    client = build_litellm_metadata_http_client()

    assert client is expected_client
    assert captured == {
        "local_address": "0.0.0.0",
        "transport": "transport",
        "timeout": MODEL_CONTEXT_METADATA_FETCH_TIMEOUT_SECONDS,
    }


async def test_remote_metadata_fetch_retries_transient_transport_failures() -> None:
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(
            200,
            json={
                "zai/glm-5.3": {
                    "litellm_provider": "zai",
                    "max_input_tokens": 1_000_000,
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await fetch_remote_litellm_model_cost_map(
            client=client,
            sleep=_no_sleep,
        )

    assert attempts == 3
    assert result == {
        "zai/glm-5.3": {
            "litellm_provider": "zai",
            "max_input_tokens": 1_000_000,
        }
    }


async def test_remote_metadata_fetch_does_not_retry_permanent_http_errors() -> None:
    attempts = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await fetch_remote_litellm_model_cost_map(
            client=client,
            sleep=_no_sleep,
        )

    assert attempts == 1
    assert result is None


def test_refresh_preserves_bundled_limit_when_collision_lacks_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {"zai/bundled-model": {"litellm_provider": "zai"}}
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_preserves_bundled_limit_for_non_mapping_collision(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost({"zai/bundled-model": "malformed"})

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


@pytest.mark.parametrize(
    "refreshed_limit",
    [
        pytest.param("600000", id="non-integer"),
        pytest.param(True, id="boolean"),
        pytest.param(1, id="below-minimum"),
        pytest.param(MAX_CONTEXT_LIMIT_TOKENS + 1, id="above-postgresql-range"),
    ],
)
def test_refresh_preserves_bundled_limit_when_collision_limit_is_invalid(
    monkeypatch,
    refreshed_limit: object,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": refreshed_limit,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_preserves_bundled_limit_when_collision_provider_is_incompatible(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "zai/bundled-model": {
                "litellm_provider": "openai",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_preserves_bundled_limit_without_provider_metadata(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {"zai/bundled-model": {"max_input_tokens": 600_000}},
    )

    publish_refreshed_litellm_model_cost(
        {
            "zai/bundled-model": {
                "litellm_provider": "openai",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_preserves_provider_agnostic_bare_bundled_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {"bundled-model": {"max_input_tokens": 600_000}},
    )

    publish_refreshed_litellm_model_cost(
        {
            "bundled-model": {
                "litellm_provider": "openai",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_preserves_provider_agnostic_slash_bearing_bundled_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {"vendor/bundled-model": {"max_input_tokens": 600_000}},
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="openrouter", remote_model_id="vendor/bundled-model"
        )
        == 600_000
    )

    publish_refreshed_litellm_model_cost(
        {
            "vendor/bundled-model": {
                "litellm_provider": "vendor",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="openrouter", remote_model_id="vendor/bundled-model"
        )
        == 600_000
    )


def test_refresh_rejects_malformed_prefixed_entry_that_shadows_bare_bundled_limit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {"zai/bundled-model": {"litellm_provider": "zai"}}
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )


def test_refresh_isolates_malformed_collision_and_publishes_valid_new_model(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "zai/bundled-model": {"litellm_provider": "zai"},
            "zai/new-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 800_000,
            },
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 600_000
    )
    assert (
        litellm_context_limit_tokens(provider_slug="zai", remote_model_id="new-model")
        == 800_000
    )


def test_refresh_replaces_bundled_limit_with_valid_collision(monkeypatch) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "zai/bundled-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="zai", remote_model_id="bundled-model"
        )
        == 700_000
    )


def test_refresh_preserves_slash_bearing_bare_model_identity(monkeypatch) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "openai/bundled-model": {
                "litellm_provider": "openrouter",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "openai/bundled-model": {
                "litellm_provider": "openai",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="openrouter", remote_model_id="openai/bundled-model"
        )
        == 600_000
    )


def test_refresh_replaces_valid_bare_collision_with_slash_in_remote_id(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "vendor/bundled-model": {
                "litellm_provider": "openrouter",
                "max_input_tokens": 600_000,
            }
        },
    )

    publish_refreshed_litellm_model_cost(
        {
            "vendor/bundled-model": {
                "litellm_provider": "openrouter",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="openrouter", remote_model_id="vendor/bundled-model"
        )
        == 700_000
    )


def test_refresh_does_not_enable_openai_compatible_metadata(monkeypatch) -> None:
    monkeypatch.setattr(model_context, "_litellm_model_cost_snapshot", {})

    publish_refreshed_litellm_model_cost(
        {
            "openai_compatible/custom-model": {
                "litellm_provider": "openai_compatible",
                "max_input_tokens": 700_000,
            }
        }
    )

    assert (
        litellm_context_limit_tokens(
            provider_slug="openai-compatible", remote_model_id="custom-model"
        )
        is None
    )


async def test_refresh_without_rows_supplies_later_native_preference(
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(model_context, "_litellm_model_cost_snapshot", {})

    async def fetch_model_cost_map():
        return {
            "zai/later-native-model": {
                "litellm_provider": "zai",
                "max_input_tokens": 750_000,
            }
        }

    updated = await reconcile_missing_model_context_limits(
        session_factory,
        fetch_model_cost_map=fetch_model_cost_map,
    )

    async with session_factory() as session:
        context = await LlmRegistryService(session).get_model_context(
            "zai", "later-native-model"
        )

    assert updated == 0
    assert context.status == "available"
    assert context.context_limit_tokens == 750_000


async def test_reconciliation_samples_rows_after_refresh_is_published(
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(model_context, "_litellm_model_cost_snapshot", {})
    fetch_started = asyncio.Event()
    release_fetch = asyncio.Event()

    async def fetch_model_cost_map():
        fetch_started.set()
        await release_fetch.wait()
        return {
            "zai/during-refresh": {
                "litellm_provider": "zai",
                "max_input_tokens": 800_000,
            }
        }

    reconciliation = asyncio.create_task(
        reconcile_missing_model_context_limits(
            session_factory,
            fetch_model_cost_map=fetch_model_cost_map,
        )
    )
    await fetch_started.wait()
    async with session_factory() as session:
        session.add(
            LlmModelContextPreference(
                provider_slug="zai",
                remote_model_id="during-refresh",
                context_limit_tokens=None,
                compaction_threshold_tokens_override=None,
            )
        )
        await session.commit()
    release_fetch.set()

    updated = await reconciliation

    async with session_factory() as session:
        row = await session.get(
            LlmModelContextPreference,
            ("zai", "during-refresh"),
        )

    assert updated == 1
    assert row is not None
    assert row.context_limit_tokens == 800_000


async def test_reconciliation_fills_only_null_native_model_limits(
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(model_context, "_litellm_model_cost_snapshot", {})
    async with session_factory() as session:
        session.add_all(
            [
                LlmModelContextPreference(
                    provider_slug="zai",
                    remote_model_id="glm-5.3",
                    context_limit_tokens=None,
                    compaction_threshold_tokens_override=None,
                ),
                LlmModelContextPreference(
                    provider_slug="zai",
                    remote_model_id="explicit",
                    context_limit_tokens=500_000,
                    compaction_threshold_tokens_override=None,
                ),
                LlmModelContextPreference(
                    provider_slug="openai-compatible",
                    remote_model_id="custom",
                    context_limit_tokens=None,
                    compaction_threshold_tokens_override=None,
                ),
            ]
        )
        await session.commit()

    fetches = 0

    async def fetch_model_cost_map():
        nonlocal fetches
        fetches += 1
        return {
            "zai/glm-5.3": {
                "litellm_provider": "zai",
                "max_input_tokens": 1_000_000,
            },
            "zai/explicit": {
                "litellm_provider": "zai",
                "max_input_tokens": 2_000_000,
            },
            "zai/created-after-reconciliation": {
                "litellm_provider": "zai",
                "max_input_tokens": 900_000,
            },
            "openai_compatible/custom": {
                "litellm_provider": "openai_compatible",
                "max_input_tokens": 700_000,
            },
        }

    updated = await reconcile_missing_model_context_limits(
        session_factory,
        fetch_model_cost_map=fetch_model_cost_map,
    )

    async with session_factory() as session:
        rows = {
            (row.provider_slug, row.remote_model_id): row.context_limit_tokens
            for row in (await session.scalars(select(LlmModelContextPreference))).all()
        }
        later_context = await LlmRegistryService(session).get_model_context(
            "zai", "created-after-reconciliation"
        )

    assert fetches == 1
    assert updated == 1
    assert rows[("zai", "glm-5.3")] == 1_000_000
    assert rows[("zai", "explicit")] == 500_000
    assert rows[("openai-compatible", "custom")] is None
    assert later_context.status == "available"
    assert later_context.context_limit_tokens == 900_000


async def test_failed_refresh_retains_bundled_metadata(
    session_factory,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        model_context,
        "_litellm_model_cost_snapshot",
        {
            "zai/bundled-existing": {
                "litellm_provider": "zai",
                "max_input_tokens": 600_000,
            },
            "zai/bundled-later": {
                "litellm_provider": "zai",
                "max_input_tokens": 650_000,
            },
        },
    )
    async with session_factory() as session:
        session.add(
            LlmModelContextPreference(
                provider_slug="zai",
                remote_model_id="bundled-existing",
                context_limit_tokens=None,
                compaction_threshold_tokens_override=None,
            )
        )
        await session.commit()

    async def failed_fetch():
        return None

    updated = await reconcile_missing_model_context_limits(
        session_factory,
        fetch_model_cost_map=failed_fetch,
    )

    async with session_factory() as session:
        existing = await session.get(
            LlmModelContextPreference,
            ("zai", "bundled-existing"),
        )
        later = await LlmRegistryService(session).get_model_context(
            "zai", "bundled-later"
        )

    assert updated == 1
    assert existing is not None
    assert existing.context_limit_tokens == 600_000
    assert later.status == "available"
    assert later.context_limit_tokens == 650_000
