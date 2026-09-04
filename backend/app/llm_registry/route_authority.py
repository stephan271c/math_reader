"""Task selection and route authority for current and captured LLM work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import httpx
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.core.config import Settings, get_settings
from app.core.exceptions import ConflictError, NotFoundError, UnprocessableEntityError
from app.llm_registry.contracts import (
    ApiKeySecret,
    ApiProtocol,
    ProviderModelRef,
    normalize_invocation_base_url,
)
from app.llm_registry.discovery_overlay import (
    DiscoveryObservation,
    authoritative_live_model_ids,
    decode_discovery_observation,
)
from app.llm_registry.litellm_catalog import litellm_catalog_snapshot
from app.llm_registry.model_context import (
    ResolvedModelContext,
    litellm_context_limit_tokens,
    resolve_model_context,
)
from app.llm_registry.model_capabilities import (
    ModelCapabilities,
    bundled_capability_fact,
    cached_model_capabilities,
    connection_capability_identity,
    provider_policy_capability_fact,
    provisional_chat_capability_fact,
    resolve_current_model_capabilities,
    validated_manual_capabilities,
)
from app.llm_registry.opencode_catalog import opencode_catalog_snapshot
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.provider_catalog import (
    durable_effective_base_url,
    provider_descriptor,
)
from app.llm_registry.reasoning_capabilities import (
    reasoning_control_for_model,
)
from app.llm_registry.schemas import (
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.secret_store import (
    EncryptedApiKey,
    LlmApiKeySecretStore,
    LlmSecretStoreError,
)
from app.llm_registry.task_routing import LlmTaskKind, ResolvedLlmRoute
from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    ReasoningEffort,
    validate_reasoning_effort,
)


@dataclass(frozen=True, slots=True)
class _EnvironmentRoute:
    model_ref: ProviderModelRef
    reasoning_effort: ReasoningEffort | None


@dataclass(frozen=True, slots=True)
class _EnvironmentProviderState:
    provider_slug: str
    base_url: str | None
    api_key: ApiKeySecret | None


class LlmTaskRouter:
    """Own task selection and route-authority precedence for one SQL session."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        secret_store: LlmApiKeySecretStore | None = None,
    ) -> None:
        self.session = session
        self._secret_store = secret_store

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
            model = await self.session.get(
                LlmProviderModel,
                (
                    environment.model_ref.provider_slug,
                    environment.model_ref.remote_model_id,
                ),
            )
            available = False
            connection, observation = await self._connection_observation(
                environment.model_ref
            )
            if model is None or connection is None:
                protocol_available = (
                    self._environment_model_is_in_saved_membership(
                        environment.model_ref,
                        observation=observation,
                    )
                    and await self._environment_capabilities_or_none(
                        environment,
                        observation=observation,
                    )
                    is not None
                )
            else:
                protocol_available = self._model_is_available(
                    environment.model_ref,
                    model,
                    connection=connection,
                    observation=observation,
                )
                if protocol_available:
                    try:
                        self._current_model_capabilities(
                            environment.model_ref,
                            model,
                            connection=connection,
                            observation=observation,
                        )
                    except ConflictError:
                        protocol_available = False
            if provider is not None and protocol_available:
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
                    else provider_descriptor(provider.slug).display_name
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
            connection, observation = await self._connection_observation(model_ref)
            available = self._model_is_available(
                model_ref, model, connection=connection, observation=observation
            )
            if available:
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
                selection.provider_slug
                if provider is None
                else provider_descriptor(provider.slug).display_name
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
        connection, observation = await self._connection_observation(model_ref)
        model = await self._require_available_catalog_model(
            model_ref,
            connection=connection,
            observation=observation,
        )
        provider = await self._provider(model_ref.provider_slug)
        await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        self._validate_reasoning_effort(
            self._current_model_capabilities(
                model_ref, model, connection=connection, observation=observation
            ),
            payload.reasoning_effort,
        )
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            selection = LlmTaskSelection(task_kind=task_kind.value)
            self.session.add(selection)
        selection.provider_slug = model_ref.provider_slug
        selection.remote_model_id = model_ref.remote_model_id
        selection.reasoning_effort = payload.reasoning_effort
        await self.session.commit()
        return await self.get_task_selection(task_kind, settings=settings)

    async def delete_task_selection(self, task_kind: LlmTaskKind) -> None:
        """Delete one explicit selection; absence is an idempotent success."""

        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is not None:
            await self.session.delete(selection)
        await self.session.commit()

    async def resolve_optional_selection_route(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
    ) -> ResolvedLlmRoute | None:
        """Resolve an explicit task route without writing or settling the session."""

        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            return None
        model_ref = ProviderModelRef(
            provider_slug=selection.provider_slug,
            remote_model_id=selection.remote_model_id,
        )
        try:
            connection, observation = await self._connection_observation(model_ref)
            model = await self._require_available_catalog_model(
                model_ref,
                connection=connection,
                observation=observation,
            )
            capabilities = self._current_model_capabilities(
                model_ref, model, connection=connection, observation=observation
            )
            return await self._build_route(
                model_ref=model_ref,
                model=model,
                capabilities=capabilities,
                task_kind=task_kind,
                settings=settings,
                reasoning_effort=validate_reasoning_effort(selection.reasoning_effort),
                persist_model_context=False,
            )
        except (ConflictError, NotFoundError, ValueError):
            return None

    async def resolve_route(
        self,
        task_kind: LlmTaskKind,
        *,
        settings: Settings,
        route_ref: ProviderModelRef | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        explicit_route_ref = route_ref is not None
        model: LlmProviderModel | None = None
        capabilities: ModelCapabilities | None = None
        if route_ref is None:
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is not None:
                route_ref = ProviderModelRef(
                    provider_slug=selection.provider_slug,
                    remote_model_id=selection.remote_model_id,
                )
                connection, observation = await self._connection_observation(route_ref)
                model = await self._require_available_catalog_model(
                    route_ref,
                    connection=connection,
                    observation=observation,
                )
                capabilities = self._current_model_capabilities(
                    route_ref, model, connection=connection, observation=observation
                )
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
                model = await self.session.get(
                    LlmProviderModel,
                    (route_ref.provider_slug, route_ref.remote_model_id),
                )
                (
                    connection,
                    observation,
                ) = await self._connection_observation(route_ref)
                if model is not None and connection is not None:
                    model = await self._require_available_catalog_model(
                        route_ref,
                        connection=connection,
                        observation=observation,
                    )
                    capabilities = self._current_model_capabilities(
                        route_ref, model, connection=connection, observation=observation
                    )
                else:
                    if not self._environment_model_is_in_saved_membership(
                        route_ref,
                        observation=observation,
                    ):
                        raise ConflictError(
                            "Selected LLM model is unavailable in the current catalog."
                        )
                    capabilities = await self._require_environment_capabilities(
                        environment,
                        observation=observation,
                    )
                if reasoning_effort is None:
                    reasoning_effort = environment.reasoning_effort
        if explicit_route_ref:
            connection, observation = await self._connection_observation(route_ref)
            model = await self._require_available_catalog_model(
                route_ref,
                connection=connection,
                observation=observation,
            )
            capabilities = self._current_model_capabilities(
                route_ref, model, connection=connection, observation=observation
            )
        if capabilities is None:
            raise RuntimeError("resolved route authority did not select capabilities")
        return await self._build_route(
            model_ref=route_ref,
            model=model,
            capabilities=capabilities,
            task_kind=task_kind,
            settings=settings,
            reasoning_effort=reasoning_effort,
        )

    async def resolve_captured_reference(
        self,
        model_ref: ProviderModelRef,
        *,
        task_kind: LlmTaskKind,
        settings: Settings,
        captured_api_protocol: ApiProtocol,
        captured_reasoning_control_kind: ReasoningControlKind | None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ResolvedLlmRoute:
        """Resolve provider state while preserving an admitted protocol snapshot."""

        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        provider = await self._provider(model_ref.provider_slug)
        base_url, api_key = await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        return self._resolved_route(
            model_ref=model_ref,
            model=model,
            capabilities=None,
            api_protocol_override=captured_api_protocol,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind_override=captured_reasoning_control_kind,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model_context=await self._persisted_model_context(model_ref),
        )

    async def resolve_context_model_ref(
        self,
        model_ref: ProviderModelRef,
        *,
        task_kind: LlmTaskKind,
        settings: Settings,
    ) -> ResolvedLlmRoute:
        """Resolve an admitted context identity without mutating registry state."""

        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        environment = self._environment_route_or_none(task_kind, settings=settings)
        if model is None and (
            environment is None or environment.model_ref != model_ref
        ):
            raise NotFoundError("LLM model was not found in the admitted catalog.")
        connection, observation = await self._connection_observation(model_ref)
        if model is not None and connection is not None:
            capabilities = self._current_model_capabilities(
                model_ref, model, connection=connection, observation=observation
            )
        else:
            if not self._environment_model_is_in_saved_membership(
                model_ref,
                observation=observation,
            ):
                raise ConflictError(
                    "Selected LLM model is unavailable in the current catalog."
                )
            capabilities = await self._require_environment_capabilities(
                cast(_EnvironmentRoute, environment),
                observation=observation,
            )
        provider = await self._provider(model_ref.provider_slug)
        base_url, api_key = await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        return self._resolved_route(
            model_ref=model_ref,
            model=model,
            capabilities=capabilities,
            api_protocol_override=None,
            reasoning_effort=None,
            reasoning_control_kind_override=None,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model_context=await self._observed_model_context(model_ref),
        )

    async def _build_route(
        self,
        *,
        model_ref: ProviderModelRef,
        model: LlmProviderModel | None,
        capabilities: ModelCapabilities | None,
        task_kind: LlmTaskKind,
        settings: Settings,
        reasoning_effort: ReasoningEffort | None,
        api_protocol_override: ApiProtocol | None = None,
        persist_model_context: bool = True,
    ) -> ResolvedLlmRoute:
        provider = await self._provider(model_ref.provider_slug)
        base_url, api_key = await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
        )
        return self._resolved_route(
            model_ref=model_ref,
            model=model,
            capabilities=capabilities,
            api_protocol_override=api_protocol_override,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind_override=None,
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            model_context=(
                await self._persisted_model_context(model_ref)
                if persist_model_context
                else await self._observed_model_context(model_ref)
            ),
        )

    @staticmethod
    def _resolved_route(
        *,
        model_ref: ProviderModelRef,
        model: LlmProviderModel | None,
        capabilities: ModelCapabilities | None,
        api_protocol_override: ApiProtocol | None,
        reasoning_effort: ReasoningEffort | None,
        reasoning_control_kind_override: ReasoningControlKind | None,
        provider: LlmProvider,
        base_url: str,
        api_key: ApiKeySecret,
        model_context: ResolvedModelContext | None,
    ) -> ResolvedLlmRoute:
        reasoning_control = (
            None if capabilities is None else capabilities.reasoning_control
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
            adapter_family=provider_descriptor(provider.slug).adapter_family,
            remote_model_id=model_ref.remote_model_id,
            api_protocol=(
                api_protocol_override
                if api_protocol_override is not None
                else cast(ModelCapabilities, capabilities).preferred_protocol
            ),
            base_url=base_url,
            api_key_secret=api_key,
            reasoning_effort=reasoning_effort,
            reasoning_control_kind=(
                reasoning_control_kind_override
                if capabilities is None
                else (None if reasoning_control is None else reasoning_control.kind)
            ),
            model_context=model_context,
        )

    async def _persisted_model_context(
        self, model_ref: ProviderModelRef
    ) -> ResolvedModelContext | None:
        result = cast(
            CursorResult[Any],
            await self.session.execute(
                postgres_insert(LlmModelContextPreference)
                .values(self._model_context_preference_values(model_ref))
                .on_conflict_do_nothing(
                    index_elements=["provider_slug", "remote_model_id"]
                )
            ),
        )
        preference = await self._required_model_context_preference(model_ref)
        if result.rowcount == 1:
            await self.session.commit()
        return self._resolved_model_context(preference)

    async def _observed_model_context(
        self, model_ref: ProviderModelRef
    ) -> ResolvedModelContext | None:
        preference = await self.session.get(
            LlmModelContextPreference,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        if preference is None:
            preference = LlmModelContextPreference(
                **self._model_context_preference_values(model_ref)
            )
        return self._resolved_model_context(preference)

    async def _required_model_context_preference(
        self, model_ref: ProviderModelRef
    ) -> LlmModelContextPreference:
        preference = await self.session.get(
            LlmModelContextPreference,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        if preference is None:
            raise RuntimeError("required model context preference row is missing")
        return preference

    @staticmethod
    def _model_context_preference_values(
        model_ref: ProviderModelRef,
    ) -> dict[str, object]:
        return {
            "provider_slug": model_ref.provider_slug,
            "remote_model_id": model_ref.remote_model_id,
            "context_limit_tokens": litellm_context_limit_tokens(
                provider_slug=model_ref.provider_slug,
                remote_model_id=model_ref.remote_model_id,
            ),
            "compaction_threshold_tokens_override": None,
        }

    @staticmethod
    def _resolved_model_context(
        preference: LlmModelContextPreference,
    ) -> ResolvedModelContext | None:
        return resolve_model_context(
            context_limit_tokens=preference.context_limit_tokens,
            compaction_threshold_tokens_override=(
                preference.compaction_threshold_tokens_override
            ),
        )

    async def _provider(self, provider_slug: str) -> LlmProvider:
        try:
            provider_descriptor(provider_slug)
        except ValueError:
            raise NotFoundError("LLM provider was not found.") from None
        provider = await self.session.get(LlmProvider, provider_slug)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _connection_or_none(
        self, provider_slug: str
    ) -> LlmProviderConnection | None:
        query = (
            select(LlmProviderConnection)
            .where(LlmProviderConnection.provider_slug == provider_slug)
            .options(undefer(LlmProviderConnection.api_key_ciphertext))
        )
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
        connection = await self._connection_or_none(provider.slug)
        if connection is not None:
            if not connection.enabled:
                raise ConflictError("Referenced LLM provider connection is disabled.")
            stored_base_url = normalize_invocation_base_url(
                connection.base_url_override
            )
            environment_base_url = (
                None if matching_environment is None else matching_environment.base_url
            )
            durable_base_url = durable_effective_base_url(
                provider.slug,
                connection.base_url_override,
            )
            base_url = stored_base_url or environment_base_url or durable_base_url
            if base_url is None:
                raise ConflictError("Referenced LLM provider has no usable base URL.")
            return base_url, self._open_connection_secret(connection)
        if matching_environment is None or matching_environment.api_key is None:
            raise ConflictError("Referenced LLM provider connection is unavailable.")
        base_url = matching_environment.base_url or durable_effective_base_url(
            provider.slug,
            None,
        )
        if base_url is None:
            raise ConflictError("Referenced LLM provider has no usable base URL.")
        return base_url, matching_environment.api_key

    def _environment_provider_state_or_none(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> _EnvironmentProviderState | None:
        if task_kind == LlmTaskKind.TITLE_GENERATION:
            return None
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
        try:
            normalized_base_url = normalize_invocation_base_url(base_url)
        except ValueError:
            normalized_base_url = None
        return _EnvironmentProviderState(
            provider_slug=str(provider),
            base_url=normalized_base_url,
            api_key=None if not api_key else ApiKeySecret(str(api_key)),
        )

    async def _require_available_catalog_model(
        self,
        model_ref: ProviderModelRef,
        *,
        connection: LlmProviderConnection | None,
        observation: DiscoveryObservation | None,
    ) -> LlmProviderModel:
        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        if model is None:
            raise ConflictError(
                "Selected LLM model is unavailable in the current catalog."
            )
        if not self._model_is_available(
            model_ref, model, connection=connection, observation=observation
        ):
            raise ConflictError(
                "Selected LLM model is unavailable in the current catalog."
            )
        return model

    def _model_is_available(
        self,
        model_ref: ProviderModelRef,
        model: LlmProviderModel,
        *,
        connection: LlmProviderConnection | None,
        observation: DiscoveryObservation | None,
    ) -> bool:
        catalog_model = litellm_catalog_snapshot().find_model(
            model_ref.provider_slug,
            model_ref.remote_model_id,
            include_deprecated=True,
        )
        if not model.enabled or (
            catalog_model is not None and catalog_model.deprecated
        ):
            return False
        descriptor = provider_descriptor(model_ref.provider_slug)
        if connection is None or not connection.enabled:
            return False
        live_model_ids = authoritative_live_model_ids(descriptor, observation)
        if live_model_ids is not None:
            return model_ref.remote_model_id in live_model_ids
        if descriptor.catalog_strategy == "manual":
            return True
        return (
            litellm_catalog_snapshot().find_model(
                model_ref.provider_slug,
                model_ref.remote_model_id,
                include_deprecated=True,
            )
            is not None
        )

    async def _connection_observation(
        self, model_ref: ProviderModelRef
    ) -> tuple[LlmProviderConnection | None, DiscoveryObservation | None]:
        connection = await self._connection_or_none(model_ref.provider_slug)
        return (
            connection,
            (
                None
                if connection is None
                else decode_discovery_observation(connection.discovery_overlay_json)
            ),
        )

    @staticmethod
    def _environment_model_is_in_saved_membership(
        model_ref: ProviderModelRef,
        *,
        observation: DiscoveryObservation | None,
    ) -> bool:
        """Gate a rowless environment route only when a saved connection owns it."""

        if observation is None:
            return True
        return model_ref.remote_model_id in {
            model.remote_model_id for model in observation.membership
        }

    def _current_model_capabilities(
        self,
        model_ref: ProviderModelRef,
        model: LlmProviderModel,
        *,
        connection: LlmProviderConnection | None,
        observation: DiscoveryObservation | None,
    ) -> ModelCapabilities:
        if (
            observation is not None
            and model_ref.remote_model_id in observation.unsupported_model_ids
        ):
            raise ConflictError(
                "Current model capability metadata is unavailable; refresh the catalog."
            )
        discovered = next(
            (
                admission
                for admission in (
                    () if observation is None else observation.capabilities
                )
                if admission.model.remote_model_id == model_ref.remote_model_id
            ),
            None,
        )

        if model.discovery_source == "manual":
            cached = cached_model_capabilities(
                model.capability_hints,
                mirrored_protocol=model.api_protocol,
            )
            effective_base_url = (
                None
                if connection is None
                else durable_effective_base_url(
                    model_ref.provider_slug,
                    connection.base_url_override,
                )
            )
            manual = (
                None
                if connection is None or effective_base_url is None
                else validated_manual_capabilities(
                    cached,
                    provider_slug=model_ref.provider_slug,
                    remote_model_id=model_ref.remote_model_id,
                    connection_identity=connection_capability_identity(
                        provider_slug=model_ref.provider_slug,
                        effective_base_url=effective_base_url,
                        credential_ciphertext=connection.api_key_ciphertext,
                    ),
                )
            )
            resolved = resolve_current_model_capabilities(manual=manual)
            if resolved is not None:
                return resolved
            raise ConflictError(
                "Current model capability metadata is unavailable; refresh the catalog."
            )

        catalog = litellm_catalog_snapshot()
        catalog_model = catalog.find_model(
            model_ref.provider_slug,
            model_ref.remote_model_id,
            include_deprecated=True,
        )
        if catalog.explicitly_unsupported(
            model_ref.provider_slug,
            model_ref.remote_model_id,
        ):
            raise ConflictError(
                "Current model capability metadata is unavailable; refresh the catalog."
            )
        bundled = (
            None
            if catalog_model is None
            else bundled_capability_fact(
                protocol=catalog_model.api_protocol,
                catalog_revision=catalog.revision,
                reasoning_control=reasoning_control_for_model(
                    provider_slug=model_ref.provider_slug,
                    remote_model_id=model_ref.remote_model_id,
                    capability_hints={},
                ),
            )
        )
        resolved = resolve_current_model_capabilities(
            discovered=(None if discovered is None else discovered.capabilities),
            provider_policy=provider_policy_capability_fact(
                provider_slug=model_ref.provider_slug
            ),
            bundled=bundled,
        )
        if resolved is not None:
            return resolved
        raise ConflictError(
            "Current model capability metadata is unavailable; refresh the catalog."
        )

    def _environment_route_or_none(
        self, task_kind: LlmTaskKind, *, settings: Settings
    ) -> _EnvironmentRoute | None:
        if task_kind == LlmTaskKind.TITLE_GENERATION:
            return None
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
    async def _environment_capabilities_or_none(
        environment: _EnvironmentRoute,
        *,
        observation: DiscoveryObservation | None = None,
    ) -> ModelCapabilities | None:
        model_ref = environment.model_ref
        if (
            observation is not None
            and model_ref.remote_model_id in observation.unsupported_model_ids
        ):
            return None
        discovered = next(
            (
                admission.capabilities
                for admission in (
                    () if observation is None else observation.capabilities
                )
                if admission.model.remote_model_id == model_ref.remote_model_id
            ),
            None,
        )
        if discovered is None and model_ref.provider_slug == "opencode":
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    snapshot = await opencode_catalog_snapshot(
                        client=client,
                        revalidate=False,
                    )
            except (httpx.HTTPError, ValueError):
                pass
            else:
                capabilities = snapshot.capabilities_by_model_id.get(
                    model_ref.remote_model_id
                )
                if capabilities is not None:
                    discovered = capabilities
                if model_ref.remote_model_id in snapshot.unsupported_model_ids:
                    return None
        try:
            reasoning_control = reasoning_control_for_model(
                provider_slug=model_ref.provider_slug,
                remote_model_id=model_ref.remote_model_id,
                capability_hints={},
            )
            provider_policy = provider_policy_capability_fact(
                provider_slug=model_ref.provider_slug,
                reasoning_control=(
                    None if discovered is not None else reasoning_control
                ),
            )
            catalog = litellm_catalog_snapshot()
            catalog_model = catalog.find_model(
                model_ref.provider_slug,
                model_ref.remote_model_id,
                include_deprecated=True,
            )
            if catalog_model is not None and catalog_model.deprecated:
                return None
            if catalog.explicitly_unsupported(
                model_ref.provider_slug,
                model_ref.remote_model_id,
            ):
                return None
            bundled = bundled_capability_fact(
                protocol=(
                    None if catalog_model is None else catalog_model.api_protocol
                ),
                catalog_revision=catalog.revision,
                reasoning_control=(
                    reasoning_control
                    if discovered is None and provider_policy is None
                    else None
                ),
            )
            resolved = resolve_current_model_capabilities(
                discovered=discovered,
                provider_policy=provider_policy,
                bundled=bundled,
            )
            if resolved is not None:
                return resolved
            return resolve_current_model_capabilities(
                provisional=provisional_chat_capability_fact(
                    provider_slug=model_ref.provider_slug,
                    reasoning_control=reasoning_control,
                )
            )
        except ValueError:
            return None

    @classmethod
    async def _require_environment_capabilities(
        cls,
        environment: _EnvironmentRoute,
        *,
        observation: DiscoveryObservation | None = None,
    ) -> ModelCapabilities:
        capabilities = await cls._environment_capabilities_or_none(
            environment,
            observation=observation,
        )
        if capabilities is None:
            raise ConflictError(
                "The environment model API protocol is unknown. Configure and enable "
                "this model in Language Model Settings before starting extraction."
            )
        return capabilities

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
        capabilities: ModelCapabilities,
        reasoning_effort: ReasoningEffort | None,
    ) -> None:
        reasoning_control = capabilities.reasoning_control
        if (
            reasoning_effort not in {None, "default"}
            and reasoning_control is not None
            and reasoning_effort not in reasoning_control.options
        ):
            raise UnprocessableEntityError(
                "Selected reasoning effort is not supported by this model."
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


__all__ = ["LlmTaskRouter"]
