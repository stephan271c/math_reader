"""Application service for registry CRUD and transactional model discovery."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Literal, cast
from uuid import UUID

import httpx
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)
from app.llm_registry.contracts import (
    ApiKeySecret,
    admit_http_base_url,
    DiscoveryCredential,
    ModelDiscoveryAdapter,
)
from app.llm_registry.discovery import UnsupportedDiscoveryError, adapters
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskAuthority,
    LlmTaskSelection,
)
from app.llm_registry.reasoning_capabilities import reasoning_control_for_model
from app.llm_registry.schemas import (
    CatalogRead,
    ConnectionStatusRead,
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelRead,
    ReasoningControlRead,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.secret_store import (
    EncryptedApiKey,
    LlmApiKeySecretStore,
    LlmSecretStoreError,
)
from app.llm_registry.task_routing import (
    LlmRouteRef,
    LlmTaskKind,
    ResolvedLlmRoute,
)
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


class LlmRegistryService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        client: httpx.AsyncClient | None = None,
        secret_store: LlmApiKeySecretStore | None = None,
    ) -> None:
        self.session = session
        self.client = client
        self._secret_store = secret_store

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
        await self._lock_provider_revision(provider_id)
        provider = await self._provider(provider_id)
        api_key = ApiKeySecret(payload.api_key.get_secret_value())
        connection = await self._connection_or_none(provider_id, with_secret=True)
        previous_base_url = (
            None if connection is None else _effective_base_url(provider, connection)
        )
        if connection is None:
            connection = LlmProviderConnection(provider_id=provider_id)
            self.session.add(connection)
        connection.base_url_override = payload.base_url_override
        connection.api_key_ciphertext = self._secrets().seal(api_key).storage_value()
        connection.enabled = payload.enabled
        if previous_base_url is not None and previous_base_url != _effective_base_url(
            provider, connection
        ):
            await self._retire_provider_models(provider)
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def update_connection(
        self, provider_id: UUID, payload: ConnectionUpdate
    ) -> ConnectionStatusRead:
        await self._lock_provider_revision(provider_id)
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id, with_secret=True)
        previous_base_url = _effective_base_url(provider, connection)
        if "base_url_override" in payload.model_fields_set:
            connection.base_url_override = payload.base_url_override
            if previous_base_url != _effective_base_url(provider, connection):
                await self._retire_provider_models(provider)
        if payload.enabled is not None:
            connection.enabled = payload.enabled
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def delete_connection(self, provider_id: UUID) -> None:
        await self._lock_provider_revision(provider_id)
        connection = await self.get_connection(provider_id)
        provider = await self._provider(provider_id)
        await self._retire_provider_models(provider)
        await self.session.delete(connection)
        await self.session.commit()

    async def list_models(self, provider_id: UUID) -> CatalogRead:
        await self._provider(provider_id)
        rows = (
            await self.session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_id == provider_id)
                .order_by(LlmProviderModel.display_name, LlmProviderModel.id)
            )
        ).all()
        return CatalogRead(
            provider_id=provider_id,
            models=[self._model_read(model) for model in rows],
        )

    async def create_manual_model(
        self,
        provider_id: UUID,
        payload: ManualModelCreate,
    ) -> ModelRead:
        await self._lock_provider_revision(provider_id)
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id)
        self._require_manual_catalog(provider, connection)
        base_url = _effective_base_url(provider, connection)
        if base_url is None:
            raise ConflictError("The provider connection does not have a base URL.")
        existing = list(
            (
                await self.session.scalars(
                    select(LlmProviderModel).where(
                        LlmProviderModel.provider_id == provider_id,
                        LlmProviderModel.remote_model_id == payload.remote_model_id,
                        LlmProviderModel.discovery_source == "manual",
                    )
                )
            ).all()
        )
        same_revision = next(
            (
                candidate
                for candidate in existing
                if _same_immutable_endpoint(
                    candidate,
                    provider_slug=provider.slug,
                    adapter_family=provider.adapter_family,
                    base_url=base_url,
                    remote_model_id=payload.remote_model_id,
                )
            ),
            None,
        )
        if same_revision is not None:
            if same_revision.available:
                raise ConflictError("This model already exists for the provider.")
            same_revision.available = True
            same_revision.display_name = payload.display_name or payload.remote_model_id
            await self.session.commit()
            return self._model_read(same_revision)
        for candidate in existing:
            candidate.available = False
        model = LlmProviderModel(
            provider_id=provider_id,
            remote_model_id=payload.remote_model_id,
            provider_slug=provider.slug,
            adapter_family=provider.adapter_family,
            base_url=base_url,
            display_name=payload.display_name or payload.remote_model_id,
            capability_hints={},
            context_limit=None,
            output_limit=None,
            discovery_source="manual",
            available=True,
        )
        self.session.add(model)
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError(
                "This immutable model revision was admitted concurrently."
            ) from exc
        return self._model_read(model)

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
        return self._model_read(model)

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
        await self._lock_provider_revision(provider_id)
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id, with_secret=True)
        if not connection.enabled:
            raise ConflictError(
                "Disabled providers or connections cannot be refreshed."
            )
        api_key = self._open_connection_secret(connection)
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
                    api_key,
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
        authority = await self.session.get(LlmTaskAuthority, task_kind.value)
        if authority is None:
            return self._unconfigured_selection(task_kind)
        if authority.mode == "environment":
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            return self._environment_selection(
                task_kind,
                settings=settings,
                registry_selection_present=selection is not None,
            )
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            return TaskSelectionRead(
                taskKind=task_kind.value,
                source="registry",
                configured=False,
                available=False,
                registrySelectionPresent=False,
                modelId=None,
                providerDisplayName=None,
                modelDisplayName=None,
                remoteModelId=None,
                reasoningEffort=None,
            )
        provider, connection, model = await self._model_records(
            selection.model_id,
            require_available=False,
        )
        available = bool(
            connection is not None
            and connection.enabled
            and self._has_valid_secret(connection)
            and model.available
        )
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="registry",
            configured=True,
            available=available,
            registrySelectionPresent=True,
            modelId=model.id,
            providerDisplayName=provider.display_name,
            modelDisplayName=model.display_name,
            remoteModelId=model.remote_model_id,
            reasoningEffort=validate_reasoning_effort(selection.reasoning_effort),
        )

    async def update_task_selection(
        self,
        task_kind: LlmTaskKind,
        payload: TaskSelectionUpdate,
        *,
        settings: Settings,
    ) -> TaskSelectionRead:
        _, _, model = await self._model_records(
            payload.model_id, require_available=True
        )
        reasoning_control = reasoning_control_for_model(
            provider_slug=model.provider_slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        if (
            payload.reasoning_effort not in {None, "default"}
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
        selection.model_id = payload.model_id
        selection.reasoning_effort = payload.reasoning_effort
        await self._set_task_authority(task_kind, mode="registry")
        await self.session.commit()
        return await self.get_task_selection(task_kind, settings=settings)

    async def update_task_authority(
        self,
        task_kind: LlmTaskKind,
        *,
        mode: Literal["registry", "environment"],
        settings: Settings,
    ) -> TaskSelectionRead:
        if mode == "registry":
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is None:
                raise ConflictError(
                    f"No registry model is selected for {task_kind.value}."
                )
        await self._set_task_authority(task_kind, mode=mode)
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
        if route_ref is None:
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is None:
                raise ConflictError(
                    f"No registry model is selected for {task_kind.value}."
                )
            route_ref = LlmRouteRef(model_id=selection.model_id)
            if reasoning_effort is None:
                reasoning_effort = validate_reasoning_effort(selection.reasoning_effort)
        provider, connection, model = await self._model_records(
            route_ref.model_id, require_available=True
        )
        reasoning_control = reasoning_control_for_model(
            provider_slug=model.provider_slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        if reasoning_effort in {None, "default"} and reasoning_control is not None:
            reasoning_effort = reasoning_control.default
        if (
            reasoning_effort is not None
            and reasoning_control is not None
            and reasoning_effort not in reasoning_control.options
        ):
            raise UnprocessableEntityError(
                "Selected reasoning effort is not supported by this model."
            )
        assert connection is not None
        return ResolvedLlmRoute(
            model_id=model.id,
            provider_slug=model.provider_slug,
            adapter_family=model.adapter_family,
            remote_model_id=model.remote_model_id,
            base_url=model.base_url,
            api_key_secret=self._open_connection_secret(connection),
            reasoning_effort=reasoning_effort,
            reasoning_control_kind=(
                None if reasoning_control is None else reasoning_control.kind
            ),
        )

    async def resolve_admitted_model(
        self,
        *,
        model_id: UUID,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        """Resolve immutable route facts and the connection's current API key."""

        provider, connection, model = await self._model_records(
            model_id, require_available=False
        )
        if connection is None or not connection.enabled:
            raise ConflictError("Referenced LLM model connection is unavailable.")
        reasoning_control = reasoning_control_for_model(
            provider_slug=model.provider_slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        if reasoning_effort in {None, "default"} and reasoning_control is not None:
            reasoning_effort = reasoning_control.default
        if (
            reasoning_effort is not None
            and reasoning_control is not None
            and reasoning_effort not in reasoning_control.options
        ):
            raise UnprocessableEntityError(
                "Selected reasoning effort is not supported by this model."
            )
        del provider
        return ResolvedLlmRoute(
            model_id=model.id,
            provider_slug=model.provider_slug,
            adapter_family=model.adapter_family,
            remote_model_id=model.remote_model_id,
            base_url=model.base_url,
            api_key_secret=self._open_connection_secret(connection),
            reasoning_effort=reasoning_effort,
            reasoning_control_kind=(
                None if reasoning_control is None else reasoning_control.kind
            ),
        )

    async def resolve_connection_api_key(self, *, model_id: UUID) -> str:
        """Resolve the current connection secret for previously admitted work."""

        model = await self.session.get(LlmProviderModel, model_id)
        if model is None:
            raise ConflictError("Referenced LLM model was deleted.")
        connection = await self._connection_or_none(model.provider_id, with_secret=True)
        if connection is None:
            raise ConflictError("Referenced LLM provider connection was deleted.")
        if not connection.enabled:
            raise ConflictError("Referenced LLM provider connection is disabled.")
        return self._open_connection_secret(connection).get_secret_value()

    async def _model_records(
        self,
        model_id: UUID,
        *,
        require_available: bool,
    ) -> tuple[LlmProvider, LlmProviderConnection | None, LlmProviderModel]:
        model = await self.session.get(LlmProviderModel, model_id)
        if model is None:
            raise NotFoundError("LLM model was not found.")
        provider = await self._provider(model.provider_id)
        connection = await self._connection_or_none(model.provider_id, with_secret=True)
        if require_available and not (
            connection is not None
            and connection.enabled
            and self._has_valid_secret(connection)
            and model.available
        ):
            raise ConflictError("Selected LLM route is disabled or unavailable.")
        return provider, connection, model

    def _environment_selection(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
        registry_selection_present: bool,
    ) -> TaskSelectionRead:
        route = self._environment_route_or_none(task_kind, settings=settings)
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="environment",
            configured=route is not None,
            available=route is not None,
            registrySelectionPresent=registry_selection_present,
            modelId=None,
            providerDisplayName=None if route is None else route.provider_slug,
            modelDisplayName=None if route is None else route.remote_model_id,
            remoteModelId=None if route is None else route.remote_model_id,
            reasoningEffort=None if route is None else route.reasoning_effort,
        )

    @staticmethod
    def _unconfigured_selection(task_kind: LlmTaskKind) -> TaskSelectionRead:
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="unconfigured",
            configured=False,
            available=False,
            registrySelectionPresent=False,
            modelId=None,
            providerDisplayName=None,
            modelDisplayName=None,
            remoteModelId=None,
            reasoningEffort=None,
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
            model_id=None,
            provider_slug=str(provider),
            adapter_family=str(provider),
            remote_model_id=str(model),
            base_url=str(base_url),
            api_key_secret=ApiKeySecret(str(api_key)),
            reasoning_effort=validate_reasoning_effort(reasoning),
            source="environment",
        )

    def resolve_environment_route(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        route = self._environment_route_or_none(task_kind, settings=settings)
        if route is None:
            raise ConflictError(f"No LLM route is configured for {task_kind.value}.")
        return (
            route
            if reasoning_effort is None
            else replace(route, reasoning_effort=reasoning_effort)
        )

    async def _replace_catalog(self, provider_id: UUID, discovered: tuple) -> None:
        now = datetime.now(UTC)
        provider = await self._provider(provider_id)
        connection = await self.get_connection(provider_id)
        base_url = _effective_base_url(provider, connection)
        if base_url is None:
            raise UnprocessableEntityError(
                "Connection requires a base URL for model admission."
            )
        existing = list(
            (
                await self.session.scalars(
                    select(LlmProviderModel).where(
                        LlmProviderModel.provider_id == provider_id
                    )
                )
            ).all()
        )
        await self.session.execute(
            update(LlmProviderModel)
            .where(
                LlmProviderModel.provider_id == provider_id,
                LlmProviderModel.discovery_source == "remote",
            )
            .values(available=False)
        )
        for item in discovered:
            manual = next(
                (
                    candidate
                    for candidate in existing
                    if candidate.discovery_source == "manual"
                    and _same_immutable_endpoint(
                        candidate,
                        provider_slug=provider.slug,
                        adapter_family=provider.adapter_family,
                        base_url=base_url,
                        remote_model_id=item.remote_model_id,
                    )
                ),
                None,
            )
            if manual is not None:
                manual.available = True
                continue
            model = next(
                (
                    candidate
                    for candidate in existing
                    if candidate.discovery_source == "remote"
                    and _same_immutable_model_route(
                        candidate,
                        provider_slug=provider.slug,
                        adapter_family=provider.adapter_family,
                        base_url=base_url,
                        remote_model_id=item.remote_model_id,
                        capability_hints=item.capability_hints,
                        context_limit=item.context_limit,
                        output_limit=item.output_limit,
                    )
                ),
                None,
            )
            if model is None:
                model = LlmProviderModel(
                    provider_id=provider_id,
                    remote_model_id=item.remote_model_id,
                    provider_slug=provider.slug,
                    adapter_family=provider.adapter_family,
                    base_url=base_url,
                    display_name=item.display_name,
                    capability_hints=item.capability_hints,
                    context_limit=item.context_limit,
                    output_limit=item.output_limit,
                    discovery_source="remote",
                    available=True,
                )
                self.session.add(model)
                existing.append(model)
            else:
                model.display_name = item.display_name
                model.available = True
        provider.catalog_refreshed_at = now
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError(
                "This immutable model revision was admitted concurrently; retry refresh."
            ) from exc

    async def _provider(self, provider_id: UUID) -> LlmProvider:
        provider = await self.session.get(LlmProvider, provider_id)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _lock_provider_revision(self, provider_id: UUID) -> None:
        """Serialize connection rotation with immutable model admission."""

        locked_provider_id = await self.session.scalar(
            update(LlmProvider)
            .where(LlmProvider.id == provider_id)
            .values(id=LlmProvider.id)
            .returning(LlmProvider.id)
        )
        if locked_provider_id is None:
            raise NotFoundError("LLM provider was not found.")

    async def _connection_or_none(
        self, provider_id: UUID, *, with_secret: bool
    ) -> LlmProviderConnection | None:
        query = select(LlmProviderConnection).where(
            LlmProviderConnection.provider_id == provider_id
        )
        if with_secret:
            query = query.options(undefer(LlmProviderConnection.api_key_ciphertext))
        return await self.session.scalar(query)

    async def _set_task_authority(
        self,
        task_kind: LlmTaskKind,
        *,
        mode: Literal["registry", "environment"],
    ) -> None:
        authority = await self.session.get(LlmTaskAuthority, task_kind.value)
        if authority is None:
            self.session.add(LlmTaskAuthority(task_kind=task_kind.value, mode=mode))
        else:
            authority.mode = mode

    async def _retire_provider_models(self, provider: LlmProvider) -> None:
        await self.session.execute(
            update(LlmProviderModel)
            .where(
                LlmProviderModel.provider_id == provider.id,
                LlmProviderModel.available.is_(True),
            )
            .values(available=False)
        )
        provider.catalog_refreshed_at = None

    def _connection_status(
        self,
        provider: LlmProvider,
        connection: LlmProviderConnection,
    ) -> ConnectionStatusRead:
        return ConnectionStatusRead(
            provider_id=connection.provider_id,
            base_url_override=_valid_base_url_or_none(connection.base_url_override),
            enabled=connection.enabled,
            configured=self._has_valid_secret(connection)
            and _effective_base_url(provider, connection) is not None,
        )

    def _secrets(self) -> LlmApiKeySecretStore:
        if self._secret_store is None:
            self._secret_store = LlmApiKeySecretStore(
                get_settings().llm_secret_encryption_key
            )
        return self._secret_store

    def _open_connection_secret(
        self, connection: LlmProviderConnection
    ) -> ApiKeySecret:
        try:
            return self._secrets().open(EncryptedApiKey(connection.api_key_ciphertext))
        except LlmSecretStoreError as exc:
            raise ConflictError(
                "The provider connection API key is unavailable."
            ) from exc

    def _has_valid_secret(self, connection: LlmProviderConnection) -> bool:
        self._open_connection_secret(connection)
        return True

    @staticmethod
    def _require_manual_catalog(
        provider: LlmProvider, connection: LlmProviderConnection
    ) -> None:
        if provider.discovery_capability != "manual":
            raise UnprocessableEntityError(
                "This provider does not accept manual model entries."
            )
        if not connection.enabled:
            raise ConflictError(
                "Disabled providers or connections cannot add manual models."
            )

    @staticmethod
    def _model_read(model: LlmProviderModel) -> ModelRead:
        reasoning_control = reasoning_control_for_model(
            provider_slug=model.provider_slug,
            remote_model_id=model.remote_model_id,
            capability_hints=model.capability_hints,
        )
        return ModelRead(
            id=model.id,
            provider_id=model.provider_id,
            remote_model_id=model.remote_model_id,
            display_name=model.display_name,
            editable=model.discovery_source == "manual",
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


def _same_immutable_model_route(
    model: LlmProviderModel,
    *,
    provider_slug: str,
    adapter_family: str,
    base_url: str,
    remote_model_id: str,
    capability_hints: object,
    context_limit: int | None,
    output_limit: int | None,
) -> bool:
    return (
        _same_immutable_endpoint(
            model,
            provider_slug=provider_slug,
            adapter_family=adapter_family,
            base_url=base_url,
            remote_model_id=remote_model_id,
        )
        and model.capability_hints == capability_hints
        and model.context_limit == context_limit
        and model.output_limit == output_limit
    )


def _same_immutable_endpoint(
    model: LlmProviderModel,
    *,
    provider_slug: str,
    adapter_family: str,
    base_url: str,
    remote_model_id: str,
) -> bool:
    return (
        model.provider_slug == provider_slug
        and model.adapter_family == adapter_family
        and model.base_url == base_url
        and model.remote_model_id == remote_model_id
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
