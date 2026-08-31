"""Application service for current-state provider routing and catalog caching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import httpx
from sqlalchemy import select, update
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
    ApiProtocol,
    ApiKeySecret,
    DiscoveredModel,
    DiscoveryCredential,
    ProviderModelRef,
    admit_api_protocol,
    admit_http_base_url,
    admit_remote_model_id,
)
from app.llm_registry.discovery import UnsupportedDiscoveryError, discovery_adapter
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
    CredentialFieldRead,
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelContextAvailableRead,
    ModelContextRead,
    ModelContextUnavailableRead,
    ModelContextUpdate,
    ModelRead,
    ProviderSummaryRead,
    ReasoningControlRead,
    RouteOptionRead,
    RouteOptionsRead,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.secret_store import (
    EncryptedApiKey,
    LlmApiKeySecretStore,
    LlmSecretStoreError,
)
from app.llm_registry.litellm_catalog import CatalogModel, litellm_catalog_snapshot
from app.llm_registry.provider_catalog import provider_descriptor, provider_descriptors
from app.llm_registry.task_routing import LlmTaskKind, ResolvedLlmRoute
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


_STATEMENT_EXTRACTION_PROTOCOL_ERROR = (
    "Statement extraction supports only Chat Completions models; "
    "API protocol 'responses' is unsupported."
)


@dataclass(frozen=True, slots=True)
class _EnvironmentRoute:
    model_ref: ProviderModelRef
    reasoning_effort: ReasoningEffort | None
    api_protocol: ApiProtocol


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

    async def list_provider_summaries(self) -> list[ProviderSummaryRead]:
        """Return one aggregate, secret-free settings read for admitted providers."""

        snapshot = litellm_catalog_snapshot()
        summaries: list[ProviderSummaryRead] = []
        for descriptor in provider_descriptors():
            provider = await self.session.get(LlmProvider, descriptor.slug)
            if provider is None:
                # Descriptors and durable provider identities are deployed together.
                # Failing closed avoids exposing a provider that cannot be persisted.
                continue
            connection = await self._connection_or_none(
                descriptor.slug, with_secret=True
            )
            connected = False
            connection_enabled = False
            if connection is not None:
                connection_enabled = connection.enabled
                try:
                    connected = self._connection_status(provider, connection).configured
                except ConflictError:
                    # One unreadable credential must not make the public provider
                    # browser unavailable or expose another provider's catalog.
                    connected = False
                    connection_enabled = False
            persisted_models = list(
                (
                    await self.session.scalars(
                        select(LlmProviderModel).where(
                            LlmProviderModel.provider_slug == descriptor.slug
                        )
                    )
                ).all()
            )
            baseline_models = snapshot.models_for_provider(descriptor.slug)
            deprecated_ids = {
                item.remote_model_id
                for item in snapshot.models_for_provider(
                    descriptor.slug, include_deprecated=True
                )
                if item.deprecated
            }
            catalog_ids = {item.remote_model_id for item in baseline_models}
            catalog_ids.update(model.remote_model_id for model in persisted_models)
            catalog_visible = connected and connection_enabled
            overlay = (
                ()
                if connection is None or not catalog_visible
                else _decode_discovery_overlay(connection.discovery_overlay_json)
            )
            catalog_ids.update(item.remote_model_id for item, _facts in overlay)
            enabled_count = sum(
                model.enabled and model.remote_model_id not in deprecated_ids
                for model in persisted_models
            )
            summaries.append(
                ProviderSummaryRead(
                    slug=descriptor.slug,
                    display_name=descriptor.display_name,
                    default_base_url=descriptor.default_base_url,
                    supports_manual_models=descriptor.supports_manual_models,
                    credential_fields=[
                        CredentialFieldRead(
                            key=field.kind,
                            label=field.label,
                            secret=field.secret,
                            required=field.required,
                        )
                        for field in descriptor.credential_fields
                    ],
                    connected=connected,
                    connection_enabled=connection_enabled,
                    enabled_model_count=enabled_count if catalog_visible else 0,
                    catalog_model_count=len(catalog_ids) if catalog_visible else 0,
                )
            )
        return summaries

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
        connection.discovery_overlay_json = None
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
        if "base_url_override" in payload.model_fields_set or payload.enabled is False:
            connection.discovery_overlay_json = None
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def delete_connection(self, provider_slug: str) -> None:
        connection = await self.get_connection(provider_slug)
        connection.discovery_overlay_json = None
        await self.session.delete(connection)
        await self.session.commit()

    async def list_models(
        self,
        provider_slug: str,
        *,
        query: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> CatalogRead:
        provider = await self._provider(provider_slug)
        connection = await self._connection_or_none(provider_slug, with_secret=True)
        if connection is None or not connection.enabled:
            return CatalogRead(models=[], total=0, offset=offset, limit=limit)
        if not self._connection_status(provider, connection).configured:
            return CatalogRead(models=[], total=0, offset=offset, limit=limit)

        rows = list(
            await self.session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == provider_slug)
                .order_by(
                    LlmProviderModel.display_name,
                    LlmProviderModel.remote_model_id,
                )
            )
        )
        persisted_by_id = {row.remote_model_id: row for row in rows}
        selected_ids = set(
            (
                await self.session.scalars(
                    select(LlmTaskSelection.remote_model_id).where(
                        LlmTaskSelection.provider_slug == provider_slug
                    )
                )
            ).all()
        )
        snapshot = litellm_catalog_snapshot()
        baseline = list(snapshot.models_for_provider(provider_slug))
        for deprecated in snapshot.models_for_provider(
            provider_slug, include_deprecated=True
        ):
            if deprecated.deprecated and (
                deprecated.remote_model_id in persisted_by_id
                or deprecated.remote_model_id in selected_ids
            ):
                baseline.append(deprecated)
        baseline_by_id = {item.remote_model_id: item for item in baseline}
        entries: list[tuple[CatalogModel | None, LlmProviderModel | None]] = [
            (item, persisted_by_id.get(item.remote_model_id))
            for item in baseline_by_id.values()
        ]
        entries.extend(
            (None, row) for row in rows if row.remote_model_id not in baseline_by_id
        )
        existing_ids = {
            row.remote_model_id
            if row is not None
            else cast(CatalogModel, item).remote_model_id
            for item, row in entries
        }
        entries.extend(
            (
                None,
                LlmProviderModel(
                    provider_slug=provider_slug,
                    remote_model_id=item.remote_model_id,
                    display_name=item.display_name,
                    api_protocol="chat_completions",
                    capability_hints=execution_facts,
                    discovery_source="remote",
                    enabled=False,
                ),
            )
            for item, execution_facts in _decode_discovery_overlay(
                connection.discovery_overlay_json
            )
            if item.remote_model_id not in existing_ids
        )
        normalized_query = (query or "").strip().casefold()
        if normalized_query:
            entries = [
                entry
                for entry in entries
                if normalized_query
                in (
                    entry[1].display_name
                    if entry[1] is not None
                    else cast(CatalogModel, entry[0]).display_name
                ).casefold()
                or normalized_query
                in (
                    entry[1].remote_model_id
                    if entry[1] is not None
                    else cast(CatalogModel, entry[0]).remote_model_id
                ).casefold()
            ]
        entries.sort(
            key=lambda entry: (
                (
                    entry[1].display_name
                    if entry[1] is not None
                    else cast(CatalogModel, entry[0]).display_name
                ).casefold(),
                (
                    entry[1].remote_model_id
                    if entry[1] is not None
                    else cast(CatalogModel, entry[0]).remote_model_id
                ),
            )
        )
        total = len(entries)
        page = entries[offset : offset + limit]
        model_ids = tuple(
            row.remote_model_id
            if row is not None
            else cast(CatalogModel, item).remote_model_id
            for item, row in page
        )
        preferences = await self._model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=model_ids,
        )
        return CatalogRead(
            models=[
                self._catalog_model_read(
                    catalog_model,
                    persisted_model,
                    context=self._model_context_read(
                        preferences.get(model_id)
                        or self._new_model_context_preference(
                            provider_slug=provider_slug,
                            remote_model_id=model_id,
                        )
                    ),
                    catalog_revision=snapshot.revision,
                )
                for (catalog_model, persisted_model), model_id in zip(
                    page, model_ids, strict=True
                )
            ],
            total=total,
            offset=offset,
            limit=limit,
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
        model.enabled = True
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

    async def enable_model(self, provider_slug: str, remote_model_id: str) -> ModelRead:
        """Idempotently admit one connected, non-deprecated catalog model."""

        provider = await self._provider(provider_slug)
        connection = await self._connection_or_none(provider_slug, with_secret=True)
        if connection is None or not connection.enabled:
            raise ConflictError(
                "Connect and enable the provider before enabling models."
            )
        if not self._connection_status(provider, connection).configured:
            raise ConflictError(
                "Connect and enable the provider before enabling models."
            )
        admitted_id = admit_remote_model_id(remote_model_id)
        snapshot = litellm_catalog_snapshot()
        catalog_model = snapshot.find_model(
            provider_slug, admitted_id, include_deprecated=True
        )
        model = await self.session.get(LlmProviderModel, (provider_slug, admitted_id))
        discovered = next(
            (
                observed
                for observed in _decode_discovery_overlay(
                    connection.discovery_overlay_json
                )
                if observed[0].remote_model_id == admitted_id
            ),
            None,
        )
        if catalog_model is not None and catalog_model.deprecated:
            if model is None or not model.enabled:
                raise ConflictError("Deprecated models cannot be newly enabled.")
        if catalog_model is None and model is None and discovered is None:
            raise NotFoundError("LLM model was not found in the provider catalog.")
        if model is None:
            display_name = (
                catalog_model.display_name
                if catalog_model is not None
                else cast(tuple[DiscoveredModel, object], discovered)[0].display_name
            )
            protocol = (
                catalog_model.api_protocol
                if catalog_model is not None
                else "chat_completions"
            )
            execution_facts = (
                freeze_model_execution_facts(
                    provider_slug=provider_slug,
                    remote_model_id=admitted_id,
                    provider_hints={},
                )
                if discovered is None
                else discovered[1]
            )
            model = LlmProviderModel(
                provider_slug=provider_slug,
                remote_model_id=admitted_id,
                display_name=display_name,
                api_protocol=protocol,
                capability_hints=execution_facts,
                discovery_source=("litellm" if catalog_model is not None else "remote"),
                enabled=True,
            )
            self.session.add(model)
        else:
            if catalog_model is not None and model.discovery_source != "manual":
                model.api_protocol = catalog_model.api_protocol
            model.enabled = True
        try:
            await self.session.commit()
        except IntegrityError:
            # Two idempotent first-enable requests may both observe no sparse
            # row. Converge on the winner without changing connection state.
            await self.session.rollback()
            model = await self.session.get(
                LlmProviderModel, (provider_slug, admitted_id)
            )
            if model is None:
                raise
            if catalog_model is not None and model.discovery_source != "manual":
                model.api_protocol = catalog_model.api_protocol
            model.enabled = True
            await self.session.commit()
        preference = await self.session.get(
            LlmModelContextPreference, (provider_slug, admitted_id)
        )
        return self._catalog_model_read(
            catalog_model,
            model,
            context=self._model_context_read(
                preference
                or self._new_model_context_preference(
                    provider_slug=provider_slug, remote_model_id=admitted_id
                )
            ),
            catalog_revision=snapshot.revision,
        )

    async def disable_model(self, provider_slug: str, remote_model_id: str) -> None:
        """Idempotently remove one model from current picker eligibility."""

        await self._provider(provider_slug)
        admitted_id = admit_remote_model_id(remote_model_id)
        model = await self.session.get(LlmProviderModel, (provider_slug, admitted_id))
        if model is not None and model.enabled:
            model.enabled = False
            await self.session.commit()

    async def list_route_options(self) -> RouteOptionsRead:
        """Return enabled models whose current provider route is connected."""

        snapshot = litellm_catalog_snapshot()
        rows = list(
            (
                await self.session.scalars(
                    select(LlmProviderModel).where(LlmProviderModel.enabled.is_(True))
                )
            ).all()
        )
        provider_slugs = {model.provider_slug for model in rows}
        providers_by_slug = {
            provider.slug: provider
            for provider in (
                await self.session.scalars(
                    select(LlmProvider).where(LlmProvider.slug.in_(provider_slugs))
                )
            ).all()
        }
        connections_by_slug = {
            connection.provider_slug: connection
            for connection in (
                await self.session.scalars(
                    select(LlmProviderConnection)
                    .where(
                        LlmProviderConnection.provider_slug.in_(provider_slugs),
                        LlmProviderConnection.enabled.is_(True),
                    )
                    .options(undefer(LlmProviderConnection.api_key_ciphertext))
                )
            ).all()
        }
        routable_provider_slugs = {
            provider_slug
            for provider_slug, connection in connections_by_slug.items()
            if (provider := providers_by_slug.get(provider_slug)) is not None
            and self._connection_status(provider, connection).configured
        }

        options: list[RouteOptionRead] = []
        for model in rows:
            if model.provider_slug not in routable_provider_slugs:
                continue
            catalog_model = snapshot.find_model(
                model.provider_slug,
                model.remote_model_id,
                include_deprecated=True,
            )
            if catalog_model is not None and catalog_model.deprecated:
                continue
            reasoning_control = reasoning_control_from_execution_facts(
                model.capability_hints
            )
            options.append(
                RouteOptionRead(
                    provider_slug=model.provider_slug,
                    provider_display_name=provider_descriptor(
                        model.provider_slug
                    ).display_name,
                    remote_model_id=model.remote_model_id,
                    model_display_name=model.display_name,
                    api_protocol=self._effective_model_protocol(model, catalog_model),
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
            )
        options.sort(
            key=lambda item: (
                item.provider_display_name.casefold(),
                item.model_display_name.casefold(),
                item.remote_model_id,
            )
        )
        return RouteOptionsRead(models=options)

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
        return await self._discover_models(provider_slug)

    async def try_models(self, provider_slug: str) -> CatalogRead:
        return await self._discover_models(provider_slug)

    async def _discover_models(self, provider_slug: str) -> CatalogRead:
        provider = await self._provider(provider_slug)
        descriptor = provider_descriptor(provider.slug)
        connection = await self.get_connection(provider_slug, with_secret=True)
        if not connection.enabled:
            raise ConflictError("Disabled provider connections cannot be refreshed.")
        if not descriptor.supports_live_discovery:
            raise UnprocessableEntityError(
                "This provider does not support model discovery."
            )
        base_url = _effective_stored_base_url(provider, connection)
        if base_url is None:
            raise UnprocessableEntityError(
                "Connection requires a base URL for discovery."
            )
        connection_identity = (
            connection.api_key_ciphertext,
            connection.base_url_override,
            connection.enabled,
        )

        adapter = discovery_adapter(provider_slug)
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
            raise ServiceUnavailableError(
                "Remote model discovery is unavailable; the cached catalog was retained."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ServiceUnavailableError(
                "Remote model discovery is unavailable; the cached catalog was retained."
            ) from exc
        finally:
            if owned_client:
                await client.aclose()

        try:
            await self._replace_catalog(
                provider_slug,
                prepared,
                expected_connection_identity=connection_identity,
            )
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
            model = await self.session.get(
                LlmProviderModel,
                (
                    environment.model_ref.provider_slug,
                    environment.model_ref.remote_model_id,
                ),
            )
            available = False
            protocol_available = not (
                task_kind == LlmTaskKind.STATEMENT_EXTRACTION
                and model is not None
                and self._effective_model_protocol(
                    model,
                    litellm_catalog_snapshot().find_model(
                        model.provider_slug,
                        model.remote_model_id,
                        include_deprecated=True,
                    ),
                )
                != "chat_completions"
            )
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
            catalog_fact = litellm_catalog_snapshot().find_model(
                selection.provider_slug,
                selection.remote_model_id,
                include_deprecated=True,
            )
            available = model.enabled and not (
                catalog_fact is not None and catalog_fact.deprecated
            )
            if (
                task_kind == LlmTaskKind.STATEMENT_EXTRACTION
                and self._effective_model_protocol(model, catalog_fact)
                != "chat_completions"
            ):
                available = False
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
        model = await self._require_available_catalog_model(model_ref)
        self._require_task_protocol(task_kind, model.api_protocol)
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
        captured_api_protocol: ApiProtocol | None = None,
    ) -> ResolvedLlmRoute:
        """Resolve symbolic identity while preserving any captured protocol."""

        if captured_api_protocol is not None:
            captured_api_protocol = admit_api_protocol(captured_api_protocol)
            self._require_task_protocol(task_kind, captured_api_protocol)
        model = await self.session.get(
            LlmProviderModel,
            (model_ref.provider_slug, model_ref.remote_model_id),
        )
        current_api_protocol = (
            None
            if model is None
            else self._effective_model_protocol(
                model,
                litellm_catalog_snapshot().find_model(
                    model.provider_slug,
                    model.remote_model_id,
                    include_deprecated=True,
                ),
            )
        )
        if captured_api_protocol is not None:
            if (
                current_api_protocol is not None
                and current_api_protocol != captured_api_protocol
            ):
                raise ConflictError(
                    f"{_task_display_name(task_kind)} queued API protocol "
                    f"'{captured_api_protocol}' conflicts with current model "
                    f"protocol '{current_api_protocol}'."
                )
            api_protocol = captured_api_protocol
        elif current_api_protocol is not None:
            api_protocol = current_api_protocol
        else:
            environment = self._environment_route_or_none(
                task_kind,
                settings=settings,
            )
            if environment is not None and environment.model_ref == model_ref:
                api_protocol = environment.api_protocol
            elif task_kind == LlmTaskKind.STATEMENT_EXTRACTION:
                raise ConflictError(
                    "Statement extraction API protocol is unknown for this legacy "
                    "execution reference."
                )
            else:
                # Non-extraction symbolic callers retain the pre-protocol route
                # contract.
                api_protocol = "chat_completions"
        self._require_task_protocol(task_kind, api_protocol)
        provider = await self._provider(model_ref.provider_slug)
        base_url, api_key = await self._resolve_provider_state(
            provider,
            task_kind=task_kind,
            settings=settings,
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
        context_preference, context_created = await self._model_context_preference(
            provider_slug=model_ref.provider_slug,
            remote_model_id=model_ref.remote_model_id,
            persist=persist_missing_context,
        )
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
            adapter_family=provider_descriptor(provider.slug).adapter_family,
            remote_model_id=model_ref.remote_model_id,
            api_protocol=api_protocol,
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
        *,
        expected_connection_identity: tuple[str, str | None, bool],
    ) -> None:
        ciphertext, base_url_override, enabled = expected_connection_identity
        result = cast(
            CursorResult[Any],
            await self.session.execute(
                update(LlmProviderConnection)
                .where(
                    LlmProviderConnection.provider_slug == provider_slug,
                    LlmProviderConnection.api_key_ciphertext == ciphertext,
                    LlmProviderConnection.base_url_override.is_not_distinct_from(
                        base_url_override
                    ),
                    LlmProviderConnection.enabled == enabled,
                )
                .values(discovery_overlay_json=_encode_discovery_overlay(prepared))
            ),
        )
        if result.rowcount != 1:
            await self.session.rollback()
            raise ConflictError(
                "The provider connection changed during model discovery."
            )
        await self.session.commit()

    @staticmethod
    def _prepare_discovered_models(
        provider_slug: str,
        discovered: tuple[DiscoveredModel, ...],
    ) -> tuple[tuple[DiscoveredModel, object], ...]:
        if not isinstance(discovered, tuple):
            raise ValueError("model discovery must return a complete tuple")
        if len(discovered) > 1_000:
            raise ValueError("model discovery returned too many model identities")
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
        try:
            provider_descriptor(provider_slug)
        except ValueError:
            raise NotFoundError("LLM provider was not found.") from None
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
                base_url = _valid_base_url_or_none(
                    provider_descriptor(provider.slug).default_base_url
                )
            if base_url is None:
                raise ConflictError("Referenced LLM provider has no usable base URL.")
            return base_url, self._open_connection_secret(connection)
        if matching_environment is None:
            raise ConflictError("Referenced LLM provider connection is unavailable.")
        if matching_environment.api_key is None:
            raise ConflictError("Referenced LLM provider connection is unavailable.")
        base_url = matching_environment.base_url or _valid_base_url_or_none(
            provider_descriptor(provider.slug).default_base_url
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
        catalog_model = litellm_catalog_snapshot().find_model(
            model_ref.provider_slug,
            model_ref.remote_model_id,
            include_deprecated=True,
        )
        if not model.enabled or (
            catalog_model is not None and catalog_model.deprecated
        ):
            raise ConflictError(
                "Selected LLM model is unavailable in the current catalog."
            )
        return model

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
            api_protocol="chat_completions",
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
        if not provider_descriptor(provider.slug).supports_manual_models:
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
        return LlmRegistryService._catalog_model_read(
            None,
            model,
            context=context,
            catalog_revision=litellm_catalog_snapshot().revision,
        )

    @staticmethod
    def _catalog_model_read(
        catalog_model: CatalogModel | None,
        model: LlmProviderModel | None,
        *,
        context: ModelContextRead,
        catalog_revision: str,
    ) -> ModelRead:
        if catalog_model is None and model is None:
            raise RuntimeError("catalog projection requires one model identity")
        catalog_fact = cast(CatalogModel, catalog_model)
        persisted = cast(LlmProviderModel, model)
        remote_model_id = (
            model.remote_model_id
            if model is not None
            else cast(CatalogModel, catalog_model).remote_model_id
        )
        display_name = (
            model.display_name
            if model is not None
            else cast(CatalogModel, catalog_model).display_name
        )
        protocol = (
            cast(CatalogModel, catalog_model).api_protocol
            if model is None
            else LlmRegistryService._effective_model_protocol(model, catalog_model)
        )
        execution_facts = (
            model.capability_hints
            if model is not None
            else freeze_model_execution_facts(
                provider_slug=catalog_fact.provider_slug,
                remote_model_id=remote_model_id,
                provider_hints={},
            )
        )
        reasoning_control = reasoning_control_from_execution_facts(execution_facts)
        return ModelRead(
            remote_model_id=remote_model_id,
            display_name=display_name,
            api_protocol=protocol,
            editable=model is not None and model.discovery_source == "manual",
            enabled=model is not None and model.enabled,
            available=catalog_model is None or not catalog_model.deprecated,
            deprecated=catalog_model is not None and catalog_model.deprecated,
            max_output_tokens=(
                None if catalog_model is None else catalog_model.maximum_output_tokens
            ),
            input_cost_per_token=(
                None if catalog_model is None else catalog_model.costs.input
            ),
            output_cost_per_token=(
                None if catalog_model is None else catalog_model.costs.output
            ),
            cache_read_input_cost_per_token=(
                None if catalog_model is None else catalog_model.costs.cache_read_input
            ),
            cache_creation_input_cost_per_token=(
                None
                if catalog_model is None
                else catalog_model.costs.cache_creation_input
            ),
            cost_unit="usd_per_token",
            input_modalities=(
                None
                if catalog_model is None or catalog_model.input_modalities is None
                else list(catalog_model.input_modalities)
            ),
            output_modalities=(
                None
                if catalog_model is None or catalog_model.output_modalities is None
                else list(catalog_model.output_modalities)
            ),
            catalog_source=(
                "litellm"
                if catalog_model is not None
                else (
                    "manual" if persisted.discovery_source == "manual" else "discovery"
                )
            ),
            catalog_revision=(
                catalog_revision if catalog_model is not None else "user-v1"
            ),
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

    @staticmethod
    def _effective_model_protocol(
        model: LlmProviderModel,
        catalog_model: CatalogModel | None,
    ) -> ApiProtocol:
        """Use the durable protocol snapshot; enabling refreshes bundled rows."""

        del catalog_model
        return model.api_protocol

    @staticmethod
    def _require_task_protocol(
        task_kind: LlmTaskKind,
        api_protocol: ApiProtocol,
    ) -> None:
        if (
            task_kind == LlmTaskKind.STATEMENT_EXTRACTION
            and api_protocol != "chat_completions"
        ):
            raise UnprocessableEntityError(_STATEMENT_EXTRACTION_PROTOCOL_ERROR)


def _valid_base_url_or_none(value: object) -> str | None:
    try:
        return admit_http_base_url(value)
    except ValueError:
        return None


def _task_display_name(task_kind: LlmTaskKind) -> str:
    if task_kind == LlmTaskKind.STATEMENT_EXTRACTION:
        return "Statement extraction"
    return task_kind.value


def _encode_discovery_overlay(
    prepared: tuple[tuple[DiscoveredModel, object], ...],
) -> dict[str, object]:
    """Encode one closed, bounded provider-connection observation."""

    return {
        "schema_version": 1,
        "models": [
            {
                "remote_model_id": item.remote_model_id,
                "display_name": item.display_name,
                "execution_facts": execution_facts,
            }
            for item, execution_facts in prepared
        ],
    }


def _decode_discovery_overlay(
    value: object,
) -> tuple[tuple[DiscoveredModel, object], ...]:
    """Strictly decode the provider-scoped V1 observation document."""

    if value is None:
        return ()
    if not isinstance(value, Mapping) or set(value) != {"schema_version", "models"}:
        raise ConflictError("Stored model discovery observation is invalid.")
    if value["schema_version"] != 1 or isinstance(value["schema_version"], bool):
        raise ConflictError("Stored model discovery observation is invalid.")
    raw_models = value["models"]
    if not isinstance(raw_models, list) or len(raw_models) > 1_000:
        raise ConflictError("Stored model discovery observation is invalid.")
    decoded: list[tuple[DiscoveredModel, object]] = []
    seen: set[str] = set()
    for raw_model in raw_models:
        if not isinstance(raw_model, Mapping) or set(raw_model) != {
            "remote_model_id",
            "display_name",
            "execution_facts",
        }:
            raise ConflictError("Stored model discovery observation is invalid.")
        try:
            remote_model_id = admit_remote_model_id(raw_model["remote_model_id"])
        except ValueError:
            raise ConflictError(
                "Stored model discovery observation is invalid."
            ) from None
        display_name = raw_model["display_name"]
        if (
            remote_model_id in seen
            or not isinstance(display_name, str)
            or not display_name.strip()
            or len(display_name) > 512
        ):
            raise ConflictError("Stored model discovery observation is invalid.")
        execution_facts = raw_model["execution_facts"]
        try:
            reasoning_control_from_execution_facts(execution_facts)
        except ValueError:
            raise ConflictError(
                "Stored model discovery observation is invalid."
            ) from None
        seen.add(remote_model_id)
        decoded.append(
            (
                DiscoveredModel(remote_model_id, display_name.strip()),
                execution_facts,
            )
        )
    return tuple(decoded)


def _effective_stored_base_url(
    provider: LlmProvider,
    connection: LlmProviderConnection,
) -> str | None:
    candidate = (
        connection.base_url_override
        if connection.base_url_override is not None
        else provider_descriptor(provider.slug).default_base_url
    )
    return _valid_base_url_or_none(candidate)
