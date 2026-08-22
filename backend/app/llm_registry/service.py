"""Application service for registry CRUD and transactional model discovery."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import httpx
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)
from app.llm_registry.contracts import (
    admit_http_base_url,
    DiscoveryCredential,
    ModelDiscoveryAdapter,
)
from app.llm_registry.discovery import UnsupportedDiscoveryError, adapters
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.reasoning_capabilities import reasoning_control_for_model
from app.llm_registry.schemas import (
    CatalogRead,
    ConnectionStatusRead,
    ConnectionUpdate,
    ConnectionUpsert,
    LlmRouteRefSchema,
    ManualModelCreate,
    ManualModelUpdate,
    ModelRead,
    ReasoningControlRead,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.task_routing import (
    LlmRouteRef,
    LlmTaskKind,
    ResolvedLlmRoute,
)
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


class LlmRegistryService:
    def __init__(
        self, session: AsyncSession, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self.session = session
        self.client = client

    async def list_providers(self) -> list[LlmProvider]:
        return list(
            (
                await self.session.scalars(
                    select(LlmProvider).order_by(
                        LlmProvider.display_name, LlmProvider.id
                    )
                )
            ).all()
        )

    async def get_connection(
        self, provider_id: UUID, *, with_secret: bool = False
    ) -> LlmProviderConnection:
        await self._provider(provider_id)
        connection = await self._connection_or_none(
            provider_id, with_secret=with_secret
        )
        if connection is None:
            raise NotFoundError("LLM provider connection was not found.")
        return connection

    async def get_connection_status(
        self, provider_id: UUID
    ) -> ConnectionStatusRead | None:
        provider = await self._provider(provider_id)
        connection = await self._connection_or_none(provider_id, with_secret=True)
        return (
            None
            if connection is None
            else self._connection_status(provider, connection)
        )

    async def put_connection(
        self, provider_id: UUID, payload: ConnectionUpsert
    ) -> ConnectionStatusRead:
        provider = await self._provider(provider_id)
        secret = {
            key: value.get_secret_value() for key, value in payload.secret_json.items()
        }
        if not _is_supported_connection(payload.authentication_kind, secret):
            raise UnprocessableEntityError(
                "Connection authentication material is incomplete."
            )
        connection = await self._connection_or_none(provider_id, with_secret=True)
        if connection is None:
            connection = LlmProviderConnection(provider_id=provider_id)
            self.session.add(connection)
        connection.base_url_override = payload.base_url_override
        connection.authentication_kind = payload.authentication_kind
        connection.secret_json = secret
        connection.enabled = payload.enabled
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def update_connection(
        self, provider_id: UUID, payload: ConnectionUpdate
    ) -> ConnectionStatusRead:
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id, with_secret=True)
        if "base_url_override" in payload.model_fields_set:
            connection.base_url_override = payload.base_url_override
        if payload.enabled is not None:
            connection.enabled = payload.enabled
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def delete_connection(self, provider_id: UUID) -> None:
        connection = await self.get_connection(provider_id)
        await self.session.delete(connection)
        await self.session.commit()

    async def list_models(self, provider_id: UUID) -> CatalogRead:
        provider = await self._provider(provider_id)
        rows = (
            await self.session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_id == provider_id)
                .order_by(LlmProviderModel.display_name, LlmProviderModel.id)
            )
        ).all()
        return CatalogRead(
            provider_id=provider_id,
            models=[self._model_read(model, provider) for model in rows],
        )

    async def create_manual_model(
        self,
        provider_id: UUID,
        payload: ManualModelCreate,
    ) -> ModelRead:
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id)
        self._require_manual_catalog(provider, connection)
        model = await self.session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == provider_id,
                LlmProviderModel.remote_model_id == payload.remote_model_id,
            )
        )
        now = datetime.now(UTC)
        if model is None:
            model = LlmProviderModel(
                provider_id=provider_id,
                remote_model_id=payload.remote_model_id,
                display_name=payload.display_name or payload.remote_model_id,
                capability_hints={},
                context_limit=None,
                output_limit=None,
                discovery_source="manual",
                discovered_at=None,
                available=True,
                last_seen_at=now,
                enabled=True,
            )
            self.session.add(model)
        elif model.available:
            raise ConflictError("This model already exists for the provider.")
        else:
            model.display_name = payload.display_name or model.display_name
            model.discovery_source = "manual"
            model.discovered_at = None
            model.available = True
            model.last_seen_at = now
            model.enabled = True
        await self.session.commit()
        return self._model_read(model, provider)

    async def update_manual_model(
        self,
        provider_id: UUID,
        model_id: UUID,
        payload: ManualModelUpdate,
    ) -> ModelRead:
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id)
        self._require_manual_catalog(provider, connection)
        model = await self.session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == provider_id,
                LlmProviderModel.id == model_id,
                LlmProviderModel.discovery_source == "manual",
            )
        )
        if model is None:
            raise NotFoundError("Manual LLM model was not found for this provider.")
        model.display_name = payload.display_name
        await self.session.commit()
        return self._model_read(model, provider)

    async def refresh_models(self, provider_id: UUID) -> CatalogRead:
        return await self._discover_models(provider_id, allow_openai_compatible=False)

    async def try_models(self, provider_id: UUID) -> CatalogRead:
        return await self._discover_models(provider_id, allow_openai_compatible=True)

    async def _discover_models(
        self,
        provider_id: UUID,
        *,
        allow_openai_compatible: bool,
    ) -> CatalogRead:
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id, with_secret=True)
        if not provider.enabled or not connection.enabled:
            raise ConflictError(
                "Disabled providers or connections cannot be refreshed."
            )
        if not _is_supported_connection(
            connection.authentication_kind, connection.secret_json
        ):
            raise ConflictError("The provider connection is malformed or unsupported.")
        compatible_attempt = (
            allow_openai_compatible and provider.slug == "openai-compatible"
        )
        if provider.discovery_capability != "remote" and not compatible_attempt:
            raise UnprocessableEntityError(
                "This provider does not support model discovery."
            )
        base_url = _effective_base_url(provider, connection)
        if not base_url:
            raise UnprocessableEntityError(
                "Connection requires a base URL for discovery."
            )
        adapter = cast(ModelDiscoveryAdapter, adapters()[provider.slug])
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=30)
        try:
            discovered = await adapter.discover(
                DiscoveryCredential(
                    provider.slug,
                    base_url,
                    connection.authentication_kind,
                    connection.secret_json,
                ),
                client=client,
            )
        except UnsupportedDiscoveryError as exc:
            if provider.slug == "openai-compatible":
                raise ServiceUnavailableError(
                    "Remote model discovery is unavailable; the cached catalog was retained."
                ) from exc
            raise UnprocessableEntityError(str(exc)) from None
        except (httpx.HTTPError, ValueError) as exc:
            raise ServiceUnavailableError(
                "Remote model discovery is unavailable; the cached catalog was retained."
            ) from exc
        finally:
            if owned_client:
                await client.aclose()
        try:
            await self._replace_catalog(provider_id, discovered)
        except Exception:
            await self.session.rollback()
            raise
        return await self.list_models(provider_id)

    async def list_task_selections(
        self, *, settings: Settings
    ) -> list[TaskSelectionRead]:
        return [
            await self.get_task_selection(task_kind, settings=settings)
            for task_kind in LlmTaskKind
        ]

    async def get_task_selection(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> TaskSelectionRead:
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            return self._environment_selection(task_kind, settings=settings)
        provider, connection, model = await self._route_records(
            LlmRouteRef(
                provider_id=selection.provider_id,
                model_id=selection.model_id,
            ),
            require_available=False,
        )
        available = bool(
            provider.enabled
            and connection is not None
            and connection.enabled
            and _is_supported_connection(
                connection.authentication_kind, connection.secret_json
            )
            and _effective_base_url(provider, connection) is not None
            and model.enabled
            and model.available
        )
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="registry",
            configured=True,
            available=available,
            route=LlmRouteRefSchema(
                providerId=provider.id,
                modelId=model.id,
            ),
            providerDisplayName=provider.display_name,
            modelDisplayName=model.display_name,
            remoteModelId=model.remote_model_id,
            reasoningEffort=validate_reasoning_effort(
                selection.options_json.get("reasoning_effort")
            ),
        )

    async def update_task_selection(
        self,
        task_kind: LlmTaskKind,
        payload: TaskSelectionUpdate,
        *,
        settings: Settings,
    ) -> TaskSelectionRead:
        route_ref = LlmRouteRef(
            provider_id=payload.provider_id,
            model_id=payload.model_id,
        )
        provider, _, model = await self._route_records(
            route_ref, require_available=True
        )
        reasoning_control = reasoning_control_for_model(
            provider_slug=provider.slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        if (
            payload.reasoning_effort is not None
            and reasoning_control is not None
            and payload.reasoning_effort not in reasoning_control.options
        ):
            raise UnprocessableEntityError(
                "Selected reasoning effort is not supported by this model."
            )
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            selection = LlmTaskSelection(task_kind=task_kind.value)
            self.session.add(selection)
        selection.provider_id = route_ref.provider_id
        selection.model_id = route_ref.model_id
        selection.options_json = {"reasoning_effort": payload.reasoning_effort}
        await self.session.commit()
        return await self.get_task_selection(task_kind, settings=settings)

    async def resolve_route(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
        route_ref: LlmRouteRef | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        reasoning_from_stored_selection = False
        if route_ref is None:
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is None:
                return self._environment_route(task_kind, settings=settings)
            route_ref = LlmRouteRef(
                provider_id=selection.provider_id,
                model_id=selection.model_id,
            )
            if reasoning_effort is None:
                reasoning_effort = validate_reasoning_effort(
                    selection.options_json.get("reasoning_effort")
                )
                reasoning_from_stored_selection = reasoning_effort is not None
        provider, connection, model = await self._route_records(
            route_ref, require_available=True
        )
        reasoning_control = reasoning_control_for_model(
            provider_slug=provider.slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        if reasoning_effort is None and reasoning_control is not None:
            reasoning_effort = reasoning_control.default
        if (
            reasoning_effort is not None
            and reasoning_control is not None
            and reasoning_effort not in reasoning_control.options
        ):
            if reasoning_from_stored_selection:
                reasoning_effort = reasoning_control.default
            else:
                raise UnprocessableEntityError(
                    "Selected reasoning effort is not supported by this model."
                )
        assert connection is not None
        base_url = _effective_base_url(provider, connection)
        if not base_url:
            raise ConflictError("Selected LLM route does not have a base URL.")
        return ResolvedLlmRoute(
            provider_id=provider.id,
            model_id=model.id,
            provider_slug=provider.slug,
            adapter_family=provider.adapter_family,
            remote_model_id=model.remote_model_id,
            base_url=base_url,
            authentication_kind=connection.authentication_kind,
            secret_json=connection.secret_json,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind=(
                None if reasoning_control is None else reasoning_control.kind
            ),
        )

    async def resolve_connection_api_key(self, *, provider_id: UUID) -> str:
        """Resolve the current connection secret for previously admitted work."""

        connection = await self._connection_or_none(provider_id, with_secret=True)
        if connection is None:
            raise ConflictError("Referenced LLM provider connection was deleted.")
        if not connection.enabled:
            raise ConflictError("Referenced LLM provider connection is disabled.")
        if connection.authentication_kind != "api_key":
            raise ConflictError(
                "Referenced LLM provider connection authentication kind is unsupported."
            )
        if not _is_supported_connection(
            connection.authentication_kind, connection.secret_json
        ):
            raise ConflictError(
                "Referenced LLM provider connection API key is unavailable."
            )
        return cast(dict[str, str], connection.secret_json)["api_key"]

    async def _route_records(
        self,
        route_ref: LlmRouteRef,
        *,
        require_available: bool,
    ) -> tuple[LlmProvider, LlmProviderConnection | None, LlmProviderModel]:
        provider = await self._provider(route_ref.provider_id)
        connection = await self._connection_or_none(
            route_ref.provider_id, with_secret=True
        )
        model = await self.session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == route_ref.provider_id,
                LlmProviderModel.id == route_ref.model_id,
            )
        )
        if model is None:
            raise NotFoundError("LLM model was not found for this provider.")
        if require_available and not (
            provider.enabled
            and connection is not None
            and connection.enabled
            and _is_supported_connection(
                connection.authentication_kind, connection.secret_json
            )
            and _effective_base_url(provider, connection) is not None
            and model.enabled
            and model.available
        ):
            raise ConflictError("Selected LLM route is disabled or unavailable.")
        return provider, connection, model

    def _environment_selection(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> TaskSelectionRead:
        route = self._environment_route_or_none(task_kind, settings=settings)
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="environment" if route is not None else "unconfigured",
            configured=route is not None,
            available=route is not None,
            route=None,
            providerDisplayName=None if route is None else route.provider_slug,
            modelDisplayName=None if route is None else route.remote_model_id,
            remoteModelId=None if route is None else route.remote_model_id,
            reasoningEffort=None if route is None else route.reasoning_effort,
        )

    def _environment_route_or_none(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> ResolvedLlmRoute | None:
        if task_kind == LlmTaskKind.STATEMENT_EXTRACTION:
            api_key = settings.app_extraction_llm_api_key
            model = settings.app_extraction_llm_model
            provider = settings.app_extraction_llm_provider or "openai"
            base_url = settings.app_extraction_llm_base_url
            reasoning = settings.app_extraction_llm_reasoning_effort
        else:
            api_key = settings.llm_api_key
            model = settings.llm_model
            provider = settings.llm_provider
            base_url = settings.llm_base_url
            reasoning = settings.llm_reasoning_effort
        if not all((api_key, model, provider, base_url)):
            return None
        return ResolvedLlmRoute(
            provider_id=None,
            model_id=None,
            provider_slug=str(provider),
            adapter_family=str(provider),
            remote_model_id=str(model),
            base_url=str(base_url),
            authentication_kind="api_key",
            secret_json={"api_key": str(api_key)},
            reasoning_effort=validate_reasoning_effort(reasoning),
            source="environment",
        )

    def _environment_route(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> ResolvedLlmRoute:
        route = self._environment_route_or_none(task_kind, settings=settings)
        if route is None:
            raise ConflictError(f"No LLM route is configured for {task_kind.value}.")
        return route

    async def _replace_catalog(self, provider_id: UUID, discovered: tuple) -> None:
        now = datetime.now(UTC)
        await self.session.execute(
            update(LlmProviderModel)
            .where(
                LlmProviderModel.provider_id == provider_id,
                LlmProviderModel.discovery_source == "remote",
            )
            .values(available=False, discovered_at=now)
        )
        for item in discovered:
            model = await self.session.scalar(
                select(LlmProviderModel).where(
                    LlmProviderModel.provider_id == provider_id,
                    LlmProviderModel.remote_model_id == item.remote_model_id,
                )
            )
            if model is None:
                model = LlmProviderModel(
                    provider_id=provider_id,
                    remote_model_id=item.remote_model_id,
                    display_name=item.display_name,
                    capability_hints=item.capability_hints,
                    context_limit=item.context_limit,
                    output_limit=item.output_limit,
                    discovery_source="remote",
                    discovered_at=now,
                    available=True,
                    last_seen_at=now,
                    enabled=True,
                )
                self.session.add(model)
            elif model.discovery_source == "remote":
                model.display_name = item.display_name
                model.capability_hints = item.capability_hints
                model.context_limit = item.context_limit
                model.output_limit = item.output_limit
                model.discovery_source = "remote"
                model.discovered_at = now
                model.available = True
                model.last_seen_at = now
                model.enabled = True
        provider = await self._provider(provider_id)
        provider.catalog_refreshed_at = now
        await self.session.commit()

    async def _provider(self, provider_id: UUID) -> LlmProvider:
        provider = await self.session.get(LlmProvider, provider_id)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _connection_or_none(
        self, provider_id: UUID, *, with_secret: bool
    ) -> LlmProviderConnection | None:
        query = select(LlmProviderConnection).where(
            LlmProviderConnection.provider_id == provider_id
        )
        if with_secret:
            query = query.options(undefer(LlmProviderConnection.secret_json))
        return await self.session.scalar(query)

    @staticmethod
    def _connection_status(
        provider: LlmProvider,
        connection: LlmProviderConnection,
    ) -> ConnectionStatusRead:
        return ConnectionStatusRead(
            provider_id=connection.provider_id,
            base_url_override=_valid_base_url_or_none(connection.base_url_override),
            authentication_kind=connection.authentication_kind,
            enabled=connection.enabled,
            configured=_is_supported_connection(
                connection.authentication_kind, connection.secret_json
            )
            and _effective_base_url(provider, connection) is not None,
        )

    @staticmethod
    def _require_manual_catalog(
        provider: LlmProvider, connection: LlmProviderConnection
    ) -> None:
        if provider.discovery_capability != "manual":
            raise UnprocessableEntityError(
                "This provider does not accept manual model entries."
            )
        if not provider.enabled or not connection.enabled:
            raise ConflictError(
                "Disabled providers or connections cannot add manual models."
            )

    @staticmethod
    def _model_read(model: LlmProviderModel, provider: LlmProvider) -> ModelRead:
        reasoning_control = reasoning_control_for_model(
            provider_slug=provider.slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        return ModelRead(
            id=model.id,
            provider_id=model.provider_id,
            remote_model_id=model.remote_model_id,
            display_name=model.display_name,
            capability_hints=model.capability_hints,
            context_limit=model.context_limit,
            output_limit=model.output_limit,
            discovery_source=model.discovery_source,
            discovered_at=model.discovered_at,
            enabled=model.enabled,
            available=model.available,
            reasoning_control=(
                None
                if reasoning_control is None
                else ReasoningControlRead(
                    kind=reasoning_control.kind,
                    options=list(reasoning_control.options),
                    default=reasoning_control.default,
                )
            ),
        )


def _is_supported_connection(authentication_kind: str, secret_json: object) -> bool:
    return (
        authentication_kind == "api_key"
        and isinstance(secret_json, dict)
        and set(secret_json) == {"api_key"}
        and isinstance(secret_json.get("api_key"), str)
        and bool(secret_json["api_key"].strip())
    )


def _valid_base_url_or_none(value: object) -> str | None:
    try:
        return admit_http_base_url(value)
    except ValueError:
        return None


def _effective_base_url(
    provider: LlmProvider,
    connection: LlmProviderConnection,
) -> str | None:
    candidate = (
        connection.base_url_override
        if connection.base_url_override is not None
        else provider.default_base_url
    )
    return _valid_base_url_or_none(candidate)
