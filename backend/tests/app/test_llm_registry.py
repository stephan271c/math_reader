from __future__ import annotations

import asyncio

import httpx
import pytest
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import delete, event, func, inspect, select

from app.core.config import Settings
from app.core.exceptions import ConflictError, ServiceUnavailableError
from app.llm_registry.contracts import (
    ApiKeySecret,
    DiscoveryCredential,
    ProviderModelRef,
    admit_api_protocol,
    admit_http_base_url,
)
from app.llm_registry.discovery import OpenAICompatibleDiscoveryAdapter
from app.llm_registry.litellm_catalog import build_litellm_catalog_snapshot
from app.llm_registry.models import LlmModelContextPreference, LlmProviderModel
from app.llm_registry.model_context import (
    MAX_CONTEXT_LIMIT_TOKENS,
    ResolvedModelContext,
    context_limit_tokens_from_litellm_model_cost,
    default_compaction_threshold_tokens,
    resolve_model_context,
)
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelContextRead,
    ModelContextUpdate,
)
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


class _SequencedTransport(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        response.request = request
        return response


@pytest.fixture(autouse=True)
def deterministic_manual_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve_chat_protocol(**_kwargs: object) -> str:
        return "chat_completions"

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_chat_protocol,
    )


@pytest.fixture
def empty_litellm_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = build_litellm_catalog_snapshot({}, revision="litellm-test")
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot", lambda: snapshot
    )


@pytest.mark.parametrize(
    ("context_limit", "expected"),
    [(2, 1), (11, 9), (100_000, 90_000), (258_000, 232_200), (400_000, 300_000)],
)
def test_default_compaction_threshold_is_bounded(
    context_limit: int, expected: int
) -> None:
    assert default_compaction_threshold_tokens(context_limit) == expected


def test_unknown_context_is_typed_unavailable_not_zero() -> None:
    result = resolve_model_context(
        context_limit_tokens=None,
        compaction_threshold_tokens_override=None,
    )

    assert result is None


def test_context_limit_one_is_rejected_by_domain_construction() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        default_compaction_threshold_tokens(1)
    with pytest.raises(ValueError, match="at least 2"):
        ResolvedModelContext(1, 1, "default")
    with pytest.raises(ValueError, match="at least 2"):
        LlmModelContextPreference(
            provider_slug="openai",
            remote_model_id="invalid",
            context_limit_tokens=1,
            compaction_threshold_tokens_override=None,
        )


def test_context_limit_is_bounded_by_the_postgresql_integer_domain() -> None:
    assert default_compaction_threshold_tokens(MAX_CONTEXT_LIMIT_TOKENS) == 300_000
    with pytest.raises(ValueError, match="at most 2147483647"):
        default_compaction_threshold_tokens(MAX_CONTEXT_LIMIT_TOKENS + 1)
    with pytest.raises(ValueError, match="at most 2147483647"):
        ResolvedModelContext(MAX_CONTEXT_LIMIT_TOKENS + 1, 300_000, "default")
    with pytest.raises(ValueError, match="at most 2147483647"):
        LlmModelContextPreference(
            provider_slug="openai",
            remote_model_id="too-large",
            context_limit_tokens=MAX_CONTEXT_LIMIT_TOKENS + 1,
            compaction_threshold_tokens_override=None,
        )


@pytest.mark.parametrize(
    ("reported_limit", "expected"),
    [
        (0, None),
        (1, None),
        (MAX_CONTEXT_LIMIT_TOKENS, MAX_CONTEXT_LIMIT_TOKENS),
        (MAX_CONTEXT_LIMIT_TOKENS + 1, None),
    ],
)
def test_provider_context_metadata_respects_the_persisted_integer_domain(
    reported_limit: int,
    expected: int | None,
) -> None:
    model_cost = {
        "openai/todo-2005-metadata": {
            "litellm_provider": "openai",
            "max_input_tokens": reported_limit,
        },
    }

    assert (
        context_limit_tokens_from_litellm_model_cost(
            model_cost, provider_slug="openai", remote_model_id="todo-2005-metadata"
        )
        == expected
    )


@pytest.mark.asyncio
async def test_catalog_route_resolution_preserves_existing_context_preferences(
    session_factory,
) -> None:
    ref = ProviderModelRef("openai-compatible", "catalog/model")
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            ref.provider_slug,
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            ref.provider_slug,
            ManualModelCreate(remote_model_id=ref.remote_model_id),
        )
        await service.update_model_context(
            ref.provider_slug,
            ref.remote_model_id,
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=80_000,
            ),
        )
        route = await LlmTaskRouter(session).resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=Settings(_env_file=None),
            route_ref=ref,
        )

    async with session_factory() as session:
        preferences = list(
            await session.scalars(
                select(LlmModelContextPreference).where(
                    LlmModelContextPreference.provider_slug == ref.provider_slug,
                    LlmModelContextPreference.remote_model_id == ref.remote_model_id,
                )
            )
        )

    assert route.model_ref == ref
    assert route.model_context == resolve_model_context(
        context_limit_tokens=100_000,
        compaction_threshold_tokens_override=80_000,
    )
    assert len(preferences) == 1
    assert preferences[0].context_limit_tokens == 100_000
    assert preferences[0].compaction_threshold_tokens_override == 80_000


@pytest.mark.asyncio
async def test_manual_model_update_and_preference_initialization_commit_once(
    session_factory,
) -> None:
    provider_slug = "openai-compatible"
    remote_model_id = "legacy/manual-model"
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            provider_slug,
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            provider_slug,
            ManualModelCreate(remote_model_id=remote_model_id),
        )
        await session.execute(
            delete(LlmModelContextPreference).where(
                LlmModelContextPreference.provider_slug == provider_slug,
                LlmModelContextPreference.remote_model_id == remote_model_id,
            )
        )
        await session.commit()

        commits = 0

        def count_commit(_session) -> None:
            nonlocal commits
            commits += 1

        event.listen(session.sync_session, "after_commit", count_commit)
        try:
            updated = await service.update_manual_model(
                provider_slug,
                remote_model_id,
                ManualModelUpdate(display_name="Renamed"),
            )
        finally:
            event.remove(session.sync_session, "after_commit", count_commit)
        preference_count = await session.scalar(
            select(func.count())
            .select_from(LlmModelContextPreference)
            .where(
                LlmModelContextPreference.provider_slug == provider_slug,
                LlmModelContextPreference.remote_model_id == remote_model_id,
            )
        )

    assert updated.display_name == "Renamed"
    assert commits == 1
    assert preference_count == 1


@pytest.mark.parametrize(
    "payload",
    [
        {
            "status": "unavailable",
            "provider_slug": "openai",
            "remote_model_id": "model",
            "context_limit_tokens": None,
        },
        {
            "status": "available",
            "provider_slug": "openai",
            "remote_model_id": "model",
            "context_limit_tokens": 100_000,
            "effective_compaction_threshold_tokens": 90_000,
            "compaction_threshold_tokens_override": None,
            "compaction_threshold_source": "override",
        },
    ],
)
def test_model_context_read_variants_reject_contradictory_fields(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(ModelContextRead).validate_python(payload)


@pytest.mark.asyncio
async def test_model_context_preferences_are_pair_specific_and_resettable(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        first = await service.update_model_context(
            "openai",
            "shared-id",
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=80_000,
            ),
        )
        other_provider = await service.update_model_context(
            "anthropic",
            "shared-id",
            ModelContextUpdate(context_limit_tokens=258_000),
        )
        other_model = await service.update_model_context(
            "openai",
            "other-id",
            ModelContextUpdate(context_limit_tokens=400_000),
        )
        reset = await service.update_model_context(
            "openai",
            "shared-id",
            ModelContextUpdate(compaction_threshold_tokens_override=None),
        )

    assert first.effective_compaction_threshold_tokens == 80_000
    assert first.compaction_threshold_source == "override"
    assert other_provider.effective_compaction_threshold_tokens == 232_200
    assert other_model.effective_compaction_threshold_tokens == 300_000
    assert reset.compaction_threshold_tokens_override is None
    assert reset.effective_compaction_threshold_tokens == 90_000
    assert reset.compaction_threshold_source == "default"


@pytest.mark.asyncio
async def test_reducing_context_limit_clears_an_invalid_override(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.update_model_context(
            "openai",
            "adjusted-model",
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=95_000,
            ),
        )
        reduced = await service.update_model_context(
            "openai",
            "adjusted-model",
            ModelContextUpdate(context_limit_tokens=90_000),
        )

    assert reduced.compaction_threshold_tokens_override is None
    assert reduced.effective_compaction_threshold_tokens == 81_000


@pytest.mark.asyncio
@pytest.mark.postgres_concurrency
async def test_concurrent_first_lazy_context_access_converges_on_one_row(
    session_factory,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_model="concurrent-environment-model",
        llm_api_key="environment-secret",
        llm_provider="openai",
        llm_base_url="https://environment.example/v1",
    )

    async def resolve_once():
        async with session_factory() as session:
            return await LlmTaskRouter(session).resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=settings,
            )

    first, second = await asyncio.gather(resolve_once(), resolve_once())
    async with session_factory() as session:
        row_count = await session.scalar(
            select(func.count())
            .select_from(LlmModelContextPreference)
            .where(
                LlmModelContextPreference.provider_slug == "openai",
                LlmModelContextPreference.remote_model_id
                == "concurrent-environment-model",
            )
        )

    assert first.model_context is None
    assert second.model_context is None
    assert row_count == 1


@pytest.mark.asyncio
async def test_catalog_listing_bulk_loads_model_context_preferences(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        for model_id in ("bulk/one", "bulk/two", "bulk/three"):
            await service.create_manual_model(
                "openai-compatible",
                ManualModelCreate(remote_model_id=model_id),
            )

        preference_selects: list[str] = []

        def capture_sql(_conn, _cursor, statement, _parameters, _context, _many):
            normalized = statement.lower()
            if (
                normalized.lstrip().startswith("select")
                and "llm_model_context_preferences" in normalized
            ):
                preference_selects.append(statement)

        assert session.bind is not None
        event.listen(session.bind.sync_engine, "before_cursor_execute", capture_sql)
        try:
            catalog = await service.list_models("openai-compatible")
        finally:
            event.remove(session.bind.sync_engine, "before_cursor_execute", capture_sql)

    assert len(catalog.models) == 3
    assert len(preference_selects) == 1


async def _discover_payload(payload: object):
    transport = _SequencedTransport([httpx.Response(200, json=payload)])
    credential = DiscoveryCredential(
        provider_slug="openai-compatible",
        base_url="https://models.test/v1",
        api_key=ApiKeySecret("secret"),
    )
    async with httpx.AsyncClient(transport=transport) as client:
        return await OpenAICompatibleDiscoveryAdapter().discover(
            credential,
            client=client,
        )


@pytest.mark.parametrize(
    "malformed_display",
    [
        pytest.param([], id="list"),
        pytest.param({}, id="mapping"),
        pytest.param(False, id="boolean"),
        pytest.param(0, id="number"),
        pytest.param("", id="blank-string"),
    ],
)
async def test_discovery_ignores_malformed_optional_display_metadata(
    malformed_display: object,
) -> None:
    discovered = await _discover_payload(
        {
            "data": [
                {
                    "id": "model-id",
                    "display_name": malformed_display,
                    "name": "Valid optional name",
                },
                {
                    "id": "remote-id-fallback",
                    "display_name": malformed_display,
                    "name": malformed_display,
                },
            ]
        }
    )

    assert [(model.remote_model_id, model.display_name) for model in discovered] == [
        ("model-id", "Valid optional name"),
        ("remote-id-fallback", "remote-id-fallback"),
    ]


async def test_discovery_falls_back_when_display_metadata_is_absent_or_null() -> None:
    discovered = await _discover_payload(
        {
            "data": [
                {"id": "id-fallback", "display_name": None, "name": None},
                {"id": "name-fallback", "display_name": None, "name": "Named"},
            ]
        }
    )

    assert [(model.remote_model_id, model.display_name) for model in discovered] == [
        ("id-fallback", "id-fallback"),
        ("name-fallback", "Named"),
    ]


@pytest.mark.asyncio
async def test_remote_refresh_atomically_replaces_mutable_cache_after_validation(
    session_factory,
    empty_litellm_catalog,
) -> None:
    transport = _SequencedTransport(
        [
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "First"},
                        {"id": "removed", "name": "Removed"},
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "Changed"},
                        {"id": "first", "name": "Duplicate"},
                    ]
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "first", "name": "Changed"},
                        {"id": "new", "name": "New"},
                    ]
                },
            ),
        ]
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))
        first = await service.refresh_models("openai")
        assert {row.remote_model_id for row in first.models} == {"first", "removed"}
        await service.update_model_context(
            "openai",
            "first",
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=77_000,
            ),
        )

        with pytest.raises(
            ServiceUnavailableError, match="cached catalog was retained"
        ):
            await service.refresh_models("openai")
        retained = await service.list_models("openai")
        assert {(row.remote_model_id, row.display_name) for row in retained.models} == {
            ("first", "First"),
            ("removed", "Removed"),
        }

        replaced = await service.refresh_models("openai")
        assert {(row.remote_model_id, row.display_name) for row in replaced.models} == {
            ("first", "Changed"),
            ("new", "New"),
        }
        preserved_context = await service.get_model_context("openai", "first")
        preference_ids = set(
            (
                await session.scalars(
                    select(LlmModelContextPreference.remote_model_id).where(
                        LlmModelContextPreference.provider_slug == "openai"
                    )
                )
            ).all()
        )

    assert preserved_context.effective_compaction_threshold_tokens == 77_000
    assert preserved_context.compaction_threshold_source == "override"
    assert preference_ids == {"first"}


@pytest.mark.asyncio
async def test_discovery_ignores_irrelevant_malformed_token_limit_metadata(
    session_factory,
    empty_litellm_catalog,
) -> None:
    payload = {
        "data": [
            {
                "id": "valid-model",
                "name": "Valid model",
                "context_limit": {"unexpected": "shape"},
                "context_window": False,
                "output_limit": "many",
                "max_output_tokens": -1,
                "max_completion_tokens": [],
                "top_provider": "not-an-object",
            }
        ]
    }
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=payload)
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))

        refreshed = await service.refresh_models("openai")

    assert [(row.remote_model_id, row.display_name) for row in refreshed.models] == [
        ("valid-model", "Valid model")
    ]


@pytest.mark.asyncio
async def test_discovery_still_rejects_malformed_consumed_model_facts_atomically(
    session_factory,
    empty_litellm_catalog,
) -> None:
    transport = _SequencedTransport(
        [
            httpx.Response(200, json={"data": [{"id": "retained"}]}),
            httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "replacement",
                            "display_name": "Replacement",
                        },
                        {"id": [], "display_name": "Malformed identity"},
                    ]
                },
            ),
        ]
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))
        await service.refresh_models("openai")

        with pytest.raises(
            ServiceUnavailableError, match="cached catalog was retained"
        ):
            await service.refresh_models("openai")
        retained = await service.list_models("openai")

    assert [row.remote_model_id for row in retained.models] == ["retained"]


@pytest.mark.asyncio
async def test_connection_mutation_invalidates_only_remote_cache(
    session_factory,
    empty_litellm_catalog,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"data": [{"id": "remote-model"}]}
                )
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection("openai", ConnectionUpsert(api_key="secret"))
        await service.refresh_models("openai")
        assert [
            row.remote_model_id for row in (await service.list_models("openai")).models
        ] == ["remote-model"]

        await service.update_connection("openai", ConnectionUpdate(enabled=False))
        assert (await service.list_models("openai")).models == []

        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="manual-secret",
                base_url_override="https://manual.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual/model"),
        )
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://changed.example/v1"),
        )
        manual = await service.list_models("openai-compatible")

    assert [(row.remote_model_id, row.editable) for row in manual.models] == [
        ("manual/model", True)
    ]


@pytest.mark.asyncio
async def test_failed_discovery_retains_manual_and_remote_entries(
    session_factory,
) -> None:
    transport = _SequencedTransport(
        [
            httpx.Response(200, json={"data": [{"id": "remote-model"}]}),
            httpx.Response(503, json={"error": "unavailable"}),
        ]
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual-model"),
        )
        first = await service.refresh_models("openai-compatible")
        assert {row.remote_model_id for row in first.models} == {
            "manual-model",
            "remote-model",
        }

        with pytest.raises(ServiceUnavailableError):
            await service.refresh_models("openai-compatible")
        retained = await service.list_models("openai-compatible")

    assert {row.remote_model_id for row in retained.models} == {
        "manual-model",
        "remote-model",
    }


@pytest.mark.asyncio
async def test_manual_model_is_current_symbolic_entry_and_usable_without_discovery(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        created = await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(
                remote_model_id="private/model",
                display_name="Private",
            ),
        )
        with pytest.raises(ConflictError, match="already exists"):
            await service.create_manual_model(
                "openai-compatible",
                ManualModelCreate(remote_model_id="private/model"),
            )

        row = await session.get(
            LlmProviderModel,
            ("openai-compatible", "private/model"),
        )

    assert created.remote_model_id == "private/model"
    assert created.editable is True
    assert row is not None
    assert row.discovery_source == "manual"


@pytest.mark.asyncio
async def test_manual_model_deletion_removes_its_context_preference(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="deleted/model"),
        )
        await service.update_model_context(
            "openai-compatible",
            "deleted/model",
            ModelContextUpdate(context_limit_tokens=100_000),
        )
        await service.delete_manual_model("openai-compatible", "deleted/model")
        preference = await session.get(
            LlmModelContextPreference,
            ("openai-compatible", "deleted/model"),
        )

    assert preference is None


def test_registry_orm_uses_symbolic_composite_model_identity() -> None:
    columns = {column.key for column in inspect(LlmProviderModel).columns}
    assert columns == {
        "provider_slug",
        "remote_model_id",
        "display_name",
        "api_protocol",
        "capability_hints",
        "discovery_source",
        "enabled",
    }
    assert tuple(column.key for column in inspect(LlmProviderModel).primary_key) == (
        "provider_slug",
        "remote_model_id",
    )


@pytest.mark.parametrize("value", ["", "responses ", "chat-completions", None, 1])
def test_api_protocol_admission_rejects_noncanonical_values(value: object) -> None:
    with pytest.raises(ValueError, match="API protocol"):
        admit_api_protocol(value)


@pytest.mark.parametrize(
    "url",
    [
        "https://opencode.ai/zen/v1/responses",
        "https://example.test/v1/chat/completions/",
    ],
)
def test_base_url_rejects_full_generation_endpoints(url: str) -> None:
    with pytest.raises(ValueError, match="enter the provider base URL"):
        admit_http_base_url(url)


def test_manual_model_write_schemas_do_not_accept_api_protocol() -> None:
    assert "api_protocol" not in ManualModelCreate.model_fields
    assert "api_protocol" not in ManualModelUpdate.model_fields
    with pytest.raises(ValidationError, match="api_protocol"):
        ManualModelCreate.model_validate(
            {"remote_model_id": "model", "api_protocol": "responses"}
        )
    with pytest.raises(ValidationError, match="api_protocol"):
        ManualModelUpdate.model_validate({"api_protocol": "responses"})


@pytest.mark.asyncio
async def test_manual_model_persists_backend_resolved_responses_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def resolve_responses_protocol(**_kwargs: object) -> str:
        return "responses"

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_responses_protocol,
    )
    settings = Settings(_env_file=None)
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        created = await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="responses-model"),
        )
        route = await LlmTaskRouter(session).resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
            route_ref=ProviderModelRef("openai-compatible", "responses-model"),
        )

    assert created.api_protocol == "responses"
    assert route.api_protocol == "responses"
