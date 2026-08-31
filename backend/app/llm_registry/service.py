"""Application service for current-state provider routing and catalog caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import httpx
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.engine import CursorResult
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
    DiscoveredModel,
    DiscoveryCredential,
    ModelDiscoveryAdapter,
    ProviderModelRef,
    admit_http_base_url,
    admit_remote_model_id,
)
from app.llm_registry.discovery import UnsupportedDiscoveryError, adapters
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.model_context import (
    litellm_context_limit_tokens,
    resolve_model_context,
)
from app.llm_registry.reasoning_capabilities import (
    freeze_model_execution_facts,
    reasoning_control_from_execution_facts,
)
from app.llm_registry.schemas import (
    CatalogRead,
    ConnectionStatusRead,
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelContextAvailableRead,
    ModelContextRead,
    ModelContextUnavailableRead,
    ModelContextUpdate,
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
from app.llm_registry.task_routing import LlmTaskKind, ResolvedLlmRoute
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


@dataclass(frozen=True, slots=True)
class _EnvironmentRoute:
    model_ref: ProviderModelRef
    reasoning_effort: ReasoningEffort | None


@dataclass(frozen=True, slots=True)
class _EnvironmentProviderState:
    provider_slug: str
    base_url: str | None
    api_key: ApiKeySecret | None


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
                        LlmProvider.display_name, LlmProvider.slug
                    )
                )
            ).all()
        )

    async def get_connection(
        self, provider_slug: str, *, with_secret: bool = False
    ) -> LlmProviderConnection:
        await self._provider(provider_slug)
        connection = await self._connection_or_none(
            provider_slug, with_secret=with_secret
        )
        if connection is None:
            raise NotFoundError("LLM provider connection was not found.")
        return connection

    async def get_connection_status(
        self, provider_slug: str
    ) -> ConnectionStatusRead | None:
        provider = await self._provider(provider_slug)
        connection = await self._connection_or_none(provider_slug, with_secret=True)
        return (
            None
            if connection is None
            else self._connection_status(provider, connection)
        )

    async def put_connection(
        self, provider_slug: str, payload: ConnectionUpsert
    ) -> ConnectionStatusRead:
        provider = await self._provider(provider_slug)
        connection = await self._connection_or_none(provider_slug, with_secret=True)
        if connection is None:
            connection = LlmProviderConnection(provider_slug=provider_slug)
            self.session.add(connection)
        connection.base_url_override = payload.base_url_override
        connection.api_key_ciphertext = (
            self._secrets()
            .seal(ApiKeySecret(payload.api_key.get_secret_value()))
            .storage_value()
        )
        connection.enabled = payload.enabled
        await self._invalidate_remote_catalog(provider_slug)
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def update_connection(
        self, provider_slug: str, payload: ConnectionUpdate
    ) -> ConnectionStatusRead:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug, with_secret=True)
        if "base_url_override" in payload.model_fields_set:
            connection.base_url_override = payload.base_url_override
        if payload.enabled is not None:
            connection.enabled = payload.enabled
        await self._invalidate_remote_catalog(provider_slug)
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def delete_connection(self, provider_slug: str) -> None:
        connection = await self.get_connection(provider_slug)
        await self._invalidate_remote_catalog(provider_slug)
        await self.session.delete(connection)
        await self.session.commit()

    async def list_models(self, provider_slug: str) -> CatalogRead:
        await self._provider(provider_slug)
        rows = (
            await self.session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == provider_slug)
                .order_by(
                    LlmProviderModel.display_name,
                    LlmProviderModel.remote_model_id,
                )
            )
        ).all()
        model_ids = tuple(model.remote_model_id for model in rows)
        preferences = await self._model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=model_ids,
        )
        missing_ids = tuple(
            model_id for model_id in model_ids if model_id not in preferences
        )
        if missing_ids:
            await self._insert_missing_model_context_preferences(
                provider_slug=provider_slug,
                remote_model_ids=missing_ids,
            )
            preferences = await self._model_context_preferences(
                provider_slug=provider_slug,
                remote_model_ids=model_ids,
            )
            await self.session.commit()
        return CatalogRead(
            models=[
                self._model_read(
                    model,
                    context=self._model_context_read(
                        preferences[model.remote_model_id]
                    ),
                )
                for model in rows
            ]
        )

    async def create_manual_model(
        self,
        provider_slug: str,
        payload: ManualModelCreate,
    ) -> ModelRead:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug)
        self._require_manual_catalog(provider, connection)
        if _effective_stored_base_url(provider, connection) is None:
            raise ConflictError("The provider connection does not have a base URL.")
        key = (provider_slug, payload.remote_model_id)
        model = await self.session.get(LlmProviderModel, key)
        if model is not None and model.discovery_source == "manual":
            raise ConflictError("This model already exists for the provider.")
        if model is None:
            model = LlmProviderModel(
                provider_slug=provider_slug,
                remote_model_id=payload.remote_model_id,
                capability_hints=freeze_model_execution_facts(
                    provider_slug=provider_slug,
                    remote_model_id=payload.remote_model_id,
                    provider_hints={},
                ),
            )
            self.session.add(model)
        model.display_name = payload.display_name or payload.remote_model_id
        model.api_protocol = payload.api_protocol
        model.discovery_source = "manual"
        await self._insert_missing_model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=(payload.remote_model_id,),
        )
        preference = await self._required_model_context_preference(
            provider_slug, payload.remote_model_id
        )
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError("This model was added concurrently.") from exc
        return self._model_read(model, context=self._model_context_read(preference))

    async def update_manual_model(
        self,
        provider_slug: str,
        remote_model_id: str,
        payload: ManualModelUpdate,
    ) -> ModelRead:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug)
        self._require_manual_catalog(provider, connection)
        model = await self.session.get(
            LlmProviderModel,
            (provider_slug, admit_remote_model_id(remote_model_id)),
        )
        if model is None or model.discovery_source != "manual":
            raise NotFoundError("Manual LLM model was not found for this provider.")
        if payload.display_name is not None:
            model.display_name = payload.display_name
        if payload.api_protocol is not None:
            model.api_protocol = payload.api_protocol
        await self._insert_missing_model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=(model.remote_model_id,),
        )
        preference = await self._required_model_context_preference(
            provider_slug,
            model.remote_model_id,
        )
        await self.session.commit()
        return self._model_read(model, context=self._model_context_read(preference))

    async def delete_manual_model(
        self, provider_slug: str, remote_model_id: str
    ) -> None:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug)
        self._require_manual_catalog(provider, connection)
        admitted_model_id = admit_remote_model_id(remote_model_id)
        model = await self.session.get(
            LlmProviderModel,
            (provider_slug, admitted_model_id),
        )
        if model is None or model.discovery_source != "manual":
            raise NotFoundError("Manual LLM model was not found for this provider.")
        await self.session.delete(model)
        preference = await self.session.get(
            LlmModelContextPreference,
            (provider_slug, admitted_model_id),
        )
        if preference is not None:
            await self.session.delete(preference)
        await self.session.commit()

    async def get_model_context(
        self, provider_slug: str, remote_model_id: str
    ) -> ModelContextRead:
        await self._provider(provider_slug)
        preference, created = await self._model_context_preference(
            provider_slug=provider_slug,
            remote_model_id=admit_remote_model_id(remote_model_id),
        )
        if created:
            await self.session.commit()
        return self._model_context_read(preference)

    async def update_model_context(
        self,
        provider_slug: str,
        remote_model_id: str,
        payload: ModelContextUpdate,
    ) -> ModelContextRead:
        await self._provider(provider_slug)
        preference, _ = await self._model_context_preference(
            provider_slug=provider_slug,
            remote_model_id=admit_remote_model_id(remote_model_id),
        )
        if "context_limit_tokens" in payload.model_fields_set:
            preference.context_limit_tokens = payload.context_limit_tokens
            if payload.context_limit_tokens is None or (
                preference.compaction_threshold_tokens_override is not None
                and preference.compaction_threshold_tokens_override
                > payload.context_limit_tokens
            ):
                preference.compaction_threshold_tokens_override = None
        if "compaction_threshold_tokens_override" in payload.model_fields_set:
            override = payload.compaction_threshold_tokens_override
            limit = preference.context_limit_tokens
            if override is not None and (limit is None or override > limit):
                raise UnprocessableEntityError(
                    "Compaction threshold must be within the model context limit."
                )
            preference.compaction_threshold_tokens_override = override
        await self.session.commit()
        return self._model_context_read(preference)

    async def refresh_models(self, provider_slug: str) -> CatalogRead:
        return await self._discover_models(provider_slug, allow_openai_compatible=False)

    async def try_models(self, provider_slug: str) -> CatalogRead:
        return await self._discover_models(provider_slug, allow_openai_compatible=True)

    async def _discover_models(
        self,
        provider_slug: str,
        *,
        allow_openai_compatible: bool,
    ) -> CatalogRead:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug, with_secret=True)
        if not connection.enabled:
            raise ConflictError("Disabled provider connections cannot be refreshed.")
        compatible_attempt = (
            allow_openai_compatible and provider_slug == "openai-compatible"
        )
        if provider.discovery_capability != "remote" and not compatible_attempt:
            raise UnprocessableEntityError(
                "This provider does not support model discovery."
            )
        base_url = _effective_stored_base_url(provider, connection)
        if base_url is None:
            raise UnprocessableEntityError(
                "Connection requires a base URL for discovery."
            )

        adapter = cast(ModelDiscoveryAdapter, adapters()[provider_slug])
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=30)
        try:
            discovered = await adapter.discover(
                DiscoveryCredential(
                    provider_slug=provider_slug,
                    base_url=base_url,
                    api_key=self._open_connection_secret(connection),
                ),
                client=client,
            )
            prepared = self._prepare_discovered_models(provider_slug, discovered)
        except UnsupportedDiscoveryError as exc:
            if provider_slug == "openai-compatible":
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
            await self._replace_catalog(provider_slug, prepared)
        except Exception:
            await self.session.rollback()
            raise
        return await self.list_models(provider_slug)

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
            environment = self._environment_route_or_none(task_kind, settings=settings)
            if environment is None:
                return self._selection_read(task_kind)
            provider = await self.session.get(
                LlmProvider, environment.model_ref.provider_slug
            )
            available = False
            if provider is not None:
                try:
                    await self._resolve_provider_state(
                        provider,
                        task_kind=task_kind,
                        settings=settings,
                    )
                except ConflictError:
                    pass
                else:
                    available = True
            return self._selection_read(
                task_kind,
                configured=True,
                available=available,
                model_ref=environment.model_ref,
                provider_display_name=(
                    environment.model_ref.provider_slug
                    if provider is None
                    else provider.display_name
                ),
                model_display_name=environment.model_ref.remote_model_id,
                reasoning_effort=environment.reasoning_effort,
            )

        model_ref = ProviderModelRef(
            provider_slug=selection.provider_slug,
            remote_model_id=selection.remote_model_id,
        )
        provider = await self.session.get(LlmProvider, selection.provider_slug)
        model = await self.session.get(
            LlmProviderModel,
            (selection.provider_slug, selection.remote_model_id),
        )
        available = False
        if provider is not None and model is not None:
            available = True
            try:
                await self._resolve_provider_state(
                    provider,
                    task_kind=task_kind,
                    settings=settings,
                )
            except ConflictError:
                available = False
        return self._selection_read(
            task_kind,
            configured=True,
            available=available,
            model_ref=model_ref,
            provider_display_name=(
                selection.provider_slug if provider is None else provider.display_name
            ),
            model_display_name=(
                selection.remote_model_id if model is None else model.display_name
            ),
            reasoning_effort=validate_reasoning_effort(selection.reasoning_effort),
        )

    async def update_task_selection(
        self,
        task_kind: LlmTaskKind,
        payload: TaskSelectionUpdate,
        *,
        settings: Settings,
    ) -> TaskSelectionRead:
        model_ref = ProviderModelRef(
            provider_slug=payload.provider_slug,
            remote_model_id=payload.remote_model_id,
        )
        model = await self._require_available_catalog_model(model_ref)
        provider = await self._provider(model_ref.provider_slug)
        await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        self._validate_reasoning_effort(model, payload.reasoning_effort)
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            selection = LlmTaskSelection(task_kind=task_kind.value)
            self.session.add(selection)
        selection.provider_slug = model_ref.provider_slug
        selection.remote_model_id = model_ref.remote_model_id
        selection.reasoning_effort = payload.reasoning_effort
        await self.session.commit()
        return await self.get_task_selection(task_kind, settings=settings)

    async def resolve_route(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
        route_ref: ProviderModelRef | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        explicit_route_ref = route_ref is not None
        if route_ref is None:
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is not None:
                route_ref = ProviderModelRef(
                    provider_slug=selection.provider_slug,
                    remote_model_id=selection.remote_model_id,
                )
                await self._require_available_catalog_model(route_ref)
                if reasoning_effort is None:
                    reasoning_effort = validate_reasoning_effort(
                        selection.reasoning_effort
                    )
            else:
                environment = self._environment_route_or_none(
                    task_kind, settings=settings
                )
                if environment is None:
                    raise ConflictError(
                        f"No LLM route is configured for {task_kind.value}."
                    )
                route_ref = environment.model_ref
                if reasoning_effort is None:
                    reasoning_effort = environment.reasoning_effort
        if explicit_route_ref:
            await self._require_available_catalog_model(route_ref)
        return await self.resolve_model_ref(
            route_ref,
            task_kind=task_kind,
            settings=settings,
            reasoning_effort=reasoning_effort,
        )

    async def resolve_model_ref(
        self,
        model_ref: ProviderModelRef,
        *,
        task_kind: LlmTaskKind,
        settings: Settings,
        reasoning_effort: ReasoningEffort | None = None,
        persist_missing_context: bool = True,
    ) -> ResolvedLlmRoute:
        """Resolve a captured symbolic reference using current provider state."""

        provider = await self._provider(model_ref.provider_slug)
        base_url, api_key = await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        execution_facts = (
            model.capability_hints
            if model is not None
            else freeze_model_execution_facts(
                provider_slug=model_ref.provider_slug,
                remote_model_id=model_ref.remote_model_id,
                provider_hints={},
            )
        )
        reasoning_control = reasoning_control_from_execution_facts(execution_facts)
        if model is None:
            context_preference, context_created = await self._model_context_preference(
                provider_slug=model_ref.provider_slug,
                remote_model_id=model_ref.remote_model_id,
                persist=persist_missing_context,
            )
        else:
            context_preference = await self._required_model_context_preference(
                model_ref.provider_slug,
                model_ref.remote_model_id,
            )
            context_created = False
        if context_created and persist_missing_context:
            await self.session.commit()
        model_context = resolve_model_context(
            context_limit_tokens=context_preference.context_limit_tokens,
            compaction_threshold_tokens_override=(
                context_preference.compaction_threshold_tokens_override
            ),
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
        return ResolvedLlmRoute(
            provider_slug=provider.slug,
            adapter_family=provider.adapter_family,
            remote_model_id=model_ref.remote_model_id,
            api_protocol=("chat_completions" if model is None else model.api_protocol),
            base_url=base_url,
            api_key_secret=api_key,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind=(
                None if reasoning_control is None else reasoning_control.kind
            ),
            model_context=model_context,
        )

    async def resolve_context_model_ref(
        self,
        model_ref: ProviderModelRef,
        *,
        task_kind: LlmTaskKind,
        settings: Settings,
    ) -> ResolvedLlmRoute:
        """Resolve an admitted context identity without mutating registry state."""

        catalog_model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        environment = self._environment_route_or_none(task_kind, settings=settings)
        if catalog_model is None and (
            environment is None or environment.model_ref != model_ref
        ):
            raise NotFoundError("LLM model was not found in the admitted catalog.")
        return await self.resolve_model_ref(
            model_ref,
            task_kind=task_kind,
            settings=settings,
            persist_missing_context=False,
        )

    async def _replace_catalog(
        self,
        provider_slug: str,
        prepared: tuple[tuple[DiscoveredModel, object], ...],
    ) -> None:
        manual_ids = set(
            (
                await self.session.scalars(
                    select(LlmProviderModel.remote_model_id).where(
                        LlmProviderModel.provider_slug == provider_slug,
                        LlmProviderModel.discovery_source == "manual",
                    )
                )
            ).all()
        )
        await self.session.execute(
            delete(LlmProviderModel).where(
                LlmProviderModel.provider_slug == provider_slug,
                LlmProviderModel.discovery_source == "remote",
            ),
            execution_options={"synchronize_session": False},
        )
        remote_model_ids: list[str] = []
        for item, execution_facts in prepared:
            if item.remote_model_id in manual_ids:
                continue
            remote_model_ids.append(item.remote_model_id)
            self.session.add(
                LlmProviderModel(
                    provider_slug=provider_slug,
                    remote_model_id=item.remote_model_id,
                    display_name=item.display_name,
                    capability_hints=execution_facts,
                    discovery_source="remote",
                )
            )
        await self._insert_missing_model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=tuple(remote_model_ids),
        )
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            raise ConflictError(
                "The provider catalog changed concurrently; retry refresh."
            ) from exc

    @staticmethod
    def _prepare_discovered_models(
        provider_slug: str,
        discovered: tuple[DiscoveredModel, ...],
    ) -> tuple[tuple[DiscoveredModel, object], ...]:
        if not isinstance(discovered, tuple):
            raise ValueError("model discovery must return a complete tuple")
        seen: set[str] = set()
        prepared: list[tuple[DiscoveredModel, object]] = []
        for item in discovered:
            remote_model_id = admit_remote_model_id(item.remote_model_id)
            if remote_model_id in seen:
                raise ValueError("model discovery returned duplicate model IDs")
            seen.add(remote_model_id)
            if not isinstance(item.display_name, str) or not item.display_name.strip():
                raise ValueError("model discovery returned an invalid display name")
            if len(item.display_name) > 512:
                raise ValueError("model discovery returned an invalid display name")
            execution_facts = freeze_model_execution_facts(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                provider_hints=item.provider_reasoning_hints,
            )
            prepared.append((item, execution_facts))
        return tuple(prepared)

    async def _provider(self, provider_slug: str) -> LlmProvider:
        provider = await self.session.get(LlmProvider, provider_slug)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _connection_or_none(
        self, provider_slug: str, *, with_secret: bool
    ) -> LlmProviderConnection | None:
        query = select(LlmProviderConnection).where(
            LlmProviderConnection.provider_slug == provider_slug
        )
        if with_secret:
            query = query.options(undefer(LlmProviderConnection.api_key_ciphertext))
        return await self.session.scalar(query)

    async def _resolve_provider_state(
        self,
        provider: LlmProvider,
        *,
        task_kind: LlmTaskKind,
        settings: Settings,
    ) -> tuple[str, ApiKeySecret]:
        environment = self._environment_provider_state_or_none(
            task_kind, settings=settings
        )
        matching_environment = (
            environment
            if environment is not None and environment.provider_slug == provider.slug
            else None
        )
        connection = await self._connection_or_none(provider.slug, with_secret=True)
        if connection is not None:
            if not connection.enabled:
                raise ConflictError("Referenced LLM provider connection is disabled.")
            base_url = _valid_base_url_or_none(connection.base_url_override)
            if base_url is None and matching_environment is not None:
                base_url = matching_environment.base_url
            if base_url is None:
                base_url = _valid_base_url_or_none(provider.default_base_url)
            if base_url is None:
                raise ConflictError("Referenced LLM provider has no usable base URL.")
            return base_url, self._open_connection_secret(connection)
        if matching_environment is None:
            raise ConflictError("Referenced LLM provider connection is unavailable.")
        if matching_environment.api_key is None:
            raise ConflictError("Referenced LLM provider connection is unavailable.")
        base_url = matching_environment.base_url or _valid_base_url_or_none(
            provider.default_base_url
        )
        if base_url is None:
            raise ConflictError("Referenced LLM provider has no usable base URL.")
        return base_url, matching_environment.api_key

    def _environment_provider_state_or_none(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> _EnvironmentProviderState | None:
        if task_kind == LlmTaskKind.STATEMENT_EXTRACTION:
            api_key = settings.app_extraction_llm_api_key
            provider = settings.app_extraction_llm_provider or "openai"
            base_url = settings.app_extraction_llm_base_url
        else:
            api_key = settings.llm_api_key
            provider = settings.llm_provider
            base_url = settings.llm_base_url
        if not provider:
            return None
        return _EnvironmentProviderState(
            provider_slug=str(provider),
            base_url=_valid_base_url_or_none(base_url),
            api_key=None if not api_key else ApiKeySecret(str(api_key)),
        )

    async def _require_available_catalog_model(
        self, model_ref: ProviderModelRef
    ) -> LlmProviderModel:
        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        if model is None:
            raise ConflictError(
                "Selected LLM model is unavailable in the current catalog."
            )
        return model

    async def _invalidate_remote_catalog(self, provider_slug: str) -> None:
        await self.session.execute(
            delete(LlmProviderModel).where(
                LlmProviderModel.provider_slug == provider_slug,
                LlmProviderModel.discovery_source == "remote",
            ),
            execution_options={"synchronize_session": False},
        )

    def _environment_route_or_none(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> _EnvironmentRoute | None:
        if task_kind == LlmTaskKind.STATEMENT_EXTRACTION:
            model = settings.app_extraction_llm_model
            reasoning = settings.app_extraction_llm_reasoning_effort
        else:
            model = settings.llm_model
            reasoning = settings.llm_reasoning_effort
        provider_state = self._environment_provider_state_or_none(
            task_kind, settings=settings
        )
        if provider_state is None or provider_state.api_key is None or not model:
            return None
        return _EnvironmentRoute(
            model_ref=ProviderModelRef(
                provider_slug=provider_state.provider_slug,
                remote_model_id=str(model),
            ),
            reasoning_effort=validate_reasoning_effort(reasoning),
        )

    @staticmethod
    def _selection_read(
        task_kind: LlmTaskKind,
        *,
        configured: bool = False,
        available: bool = False,
        model_ref: ProviderModelRef | None = None,
        provider_display_name: str | None = None,
        model_display_name: str | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> TaskSelectionRead:
        return TaskSelectionRead(
            taskKind=task_kind.value,
            configured=configured,
            available=available,
            providerSlug=None if model_ref is None else model_ref.provider_slug,
            remoteModelId=None if model_ref is None else model_ref.remote_model_id,
            providerDisplayName=provider_display_name,
            modelDisplayName=model_display_name,
            reasoningEffort=reasoning_effort,
        )

    @staticmethod
    def _validate_reasoning_effort(
        model: LlmProviderModel,
        reasoning_effort: ReasoningEffort | None,
    ) -> None:
        reasoning_control = reasoning_control_from_execution_facts(
            model.capability_hints
        )
        if (
            reasoning_effort not in {None, "default"}
            and reasoning_control is not None
            and reasoning_effort not in reasoning_control.options
        ):
            raise UnprocessableEntityError(
                "Selected reasoning effort is not supported by this model."
            )

    def _connection_status(
        self,
        provider: LlmProvider,
        connection: LlmProviderConnection,
    ) -> ConnectionStatusRead:
        return ConnectionStatusRead(
            base_url_override=_valid_base_url_or_none(connection.base_url_override),
            enabled=connection.enabled,
            configured=(
                self._has_valid_secret(connection)
                and _effective_stored_base_url(provider, connection) is not None
            ),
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
                "Disabled provider connections cannot add manual models."
            )

    async def _model_context_preference(
        self,
        *,
        provider_slug: str,
        remote_model_id: str,
        persist: bool = True,
    ) -> tuple[LlmModelContextPreference, bool]:
        key = (provider_slug, remote_model_id)
        if not persist:
            preference = await self.session.get(LlmModelContextPreference, key)
            if preference is not None:
                return preference, False
            return self._new_model_context_preference(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
            ), True
        result = cast(
            CursorResult[Any],
            await self.session.execute(
                postgres_insert(LlmModelContextPreference)
                .values(
                    self._model_context_preference_values(
                        provider_slug=provider_slug,
                        remote_model_id=remote_model_id,
                    )
                )
                .on_conflict_do_nothing(
                    index_elements=["provider_slug", "remote_model_id"]
                )
            ),
        )
        preference = await self._required_model_context_preference(
            provider_slug, remote_model_id
        )
        return preference, result.rowcount == 1

    async def _model_context_preferences(
        self,
        *,
        provider_slug: str,
        remote_model_ids: tuple[str, ...],
    ) -> dict[str, LlmModelContextPreference]:
        if not remote_model_ids:
            return {}
        rows = (
            await self.session.scalars(
                select(LlmModelContextPreference).where(
                    LlmModelContextPreference.provider_slug == provider_slug,
                    LlmModelContextPreference.remote_model_id.in_(remote_model_ids),
                )
            )
        ).all()
        return {row.remote_model_id: row for row in rows}

    async def _insert_missing_model_context_preferences(
        self,
        *,
        provider_slug: str,
        remote_model_ids: tuple[str, ...],
    ) -> None:
        if not remote_model_ids:
            return
        await self.session.execute(
            postgres_insert(LlmModelContextPreference)
            .values(
                [
                    self._model_context_preference_values(
                        provider_slug=provider_slug,
                        remote_model_id=remote_model_id,
                    )
                    for remote_model_id in remote_model_ids
                ]
            )
            .on_conflict_do_nothing(index_elements=["provider_slug", "remote_model_id"])
        )

    async def _required_model_context_preference(
        self, provider_slug: str, remote_model_id: str
    ) -> LlmModelContextPreference:
        preference = await self.session.get(
            LlmModelContextPreference, (provider_slug, remote_model_id)
        )
        if preference is None:
            raise RuntimeError("required model context preference row is missing")
        return preference

    @staticmethod
    def _model_context_preference_values(
        *, provider_slug: str, remote_model_id: str
    ) -> dict[str, object]:
        return {
            "provider_slug": provider_slug,
            "remote_model_id": remote_model_id,
            "context_limit_tokens": litellm_context_limit_tokens(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
            ),
            "compaction_threshold_tokens_override": None,
        }

    @classmethod
    def _new_model_context_preference(
        cls, *, provider_slug: str, remote_model_id: str
    ) -> LlmModelContextPreference:
        return LlmModelContextPreference(
            **cls._model_context_preference_values(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
            )
        )

    @staticmethod
    def _model_context_read(
        preference: LlmModelContextPreference,
    ) -> ModelContextRead:
        resolved = resolve_model_context(
            context_limit_tokens=preference.context_limit_tokens,
            compaction_threshold_tokens_override=(
                preference.compaction_threshold_tokens_override
            ),
        )
        if resolved is None:
            return ModelContextUnavailableRead(
                status="unavailable",
                provider_slug=preference.provider_slug,
                remote_model_id=preference.remote_model_id,
            )
        return ModelContextAvailableRead(
            status="available",
            provider_slug=preference.provider_slug,
            remote_model_id=preference.remote_model_id,
            context_limit_tokens=resolved.context_limit_tokens,
            effective_compaction_threshold_tokens=(
                resolved.effective_compaction_threshold_tokens
            ),
            compaction_threshold_tokens_override=(
                preference.compaction_threshold_tokens_override
            ),
            compaction_threshold_source=resolved.compaction_threshold_source,
        )

    @staticmethod
    def _model_read(model: LlmProviderModel, *, context: ModelContextRead) -> ModelRead:
        reasoning_control = reasoning_control_from_execution_facts(
            model.capability_hints
        )
        return ModelRead(
            remote_model_id=model.remote_model_id,
            display_name=model.display_name,
            api_protocol=model.api_protocol,
            editable=model.discovery_source == "manual",
            reasoning_control=(
                None
                if reasoning_control is None
                else ReasoningControlRead(
                    kind=reasoning_control.kind,
                    options=list(reasoning_control.options),
                    default=reasoning_control.default,
                )
            ),
            context=context,
        )


def _valid_base_url_or_none(value: object) -> str | None:
    try:
        return admit_http_base_url(value)
    except ValueError:
        return None


def _effective_stored_base_url(
    provider: LlmProvider,
    connection: LlmProviderConnection,
) -> str | None:
    candidate = (
        connection.base_url_override
        if connection.base_url_override is not None
        else provider.default_base_url
    )
    return _valid_base_url_or_none(candidate)
