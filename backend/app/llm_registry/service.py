"""Application service for current-state provider routing and catalog caching."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import httpx
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.core.config import get_settings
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
    admit_remote_model_id,
)
from app.llm_registry.discovery import UnsupportedDiscoveryError, discovery_adapter
from app.llm_registry.discovery_overlay import (
    DiscoveredModelAdmission as _DiscoveredModelAdmission,
    DiscoveryObservation as _DiscoveryObservation,
    authoritative_live_model_ids as _authoritative_live_model_ids,
    current_discovery_observation as _current_discovery_observation,
    decode_discovery_overlay as _decode_discovery_overlay,
    encode_discovery_overlay as _encode_discovery_overlay,
)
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
from app.llm_registry.model_capabilities import (
    CapabilitySourceKind,
    CapabilitySourceRef,
    ModelCapabilities,
    build_model_capabilities,
    bundled_capability_fact,
    cached_model_capabilities,
    connection_capability_identity,
    encode_model_capabilities,
    manual_capability_source_revision,
    protocol_capability_fact,
    provider_policy_capability_fact,
    provisional_chat_capability_fact,
    resolve_current_model_capabilities,
    stable_capability_source_revision,
    validated_manual_capabilities,
)
from app.llm_registry.reasoning_capabilities import (
    ModelReasoningControl,
    reasoning_control_for_model,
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
)
from app.llm_registry.secret_store import (
    EncryptedApiKey,
    LlmApiKeySecretStore,
    LlmSecretStoreError,
)
from app.llm_registry.litellm_catalog import CatalogModel, litellm_catalog_snapshot
from app.llm_registry.provider_catalog import (
    durable_effective_base_url,
    prioritized_model_ids_for_endpoint,
    provider_descriptor,
    provider_descriptors,
)
from app.llm_registry.protocol_resolution import (
    ProtocolResolutionError,
    resolve_model_api_protocol,
)


_MAX_MANUAL_PROTOCOL_VALIDATIONS = 20


@dataclass(frozen=True, slots=True)
class _CatalogEntry:
    catalog_model: CatalogModel | None
    persisted_model: LlmProviderModel | None
    observed_model: DiscoveredModel | None
    discovered: _DiscoveredModelAdmission | None

    @property
    def remote_model_id(self) -> str:
        if self.persisted_model is not None:
            return self.persisted_model.remote_model_id
        if self.catalog_model is not None:
            return self.catalog_model.remote_model_id
        return cast(DiscoveredModel, self.observed_model).remote_model_id

    @property
    def display_name(self) -> str:
        if self.persisted_model is not None:
            return self.persisted_model.display_name
        if self.catalog_model is not None:
            return self.catalog_model.display_name
        return cast(DiscoveredModel, self.observed_model).display_name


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
            catalog_visible = connected and connection_enabled
            catalog_error: str | None = None
            catalog_refresh_required = False
            catalog_count = 0
            enabled_count = 0
            if catalog_visible:
                assert connection is not None
                try:
                    baseline_models = snapshot.models_for_provider(descriptor.slug)
                    deprecated_ids = {
                        item.remote_model_id
                        for item in snapshot.models_for_provider(
                            descriptor.slug, include_deprecated=True
                        )
                        if item.deprecated
                    }
                    live_model_ids = _authoritative_live_model_ids(
                        descriptor, connection.discovery_overlay_json
                    )
                    fallback_ids = frozenset(
                        item.remote_model_id for item in baseline_models
                    )
                    membership = (
                        live_model_ids
                        if live_model_ids is not None
                        else (
                            None
                            if descriptor.catalog_strategy == "manual"
                            else fallback_ids
                        )
                    )
                    observed_ids = {
                        admission.model.remote_model_id
                        for admission in _decode_discovery_overlay(
                            connection.discovery_overlay_json
                        )
                    }
                    observation = _current_discovery_observation(
                        connection.discovery_overlay_json
                    )
                    catalog_refresh_required = descriptor.supports_live_discovery and (
                        observation is None
                        or observation.refreshed_at is None
                        or observation.refreshed_at
                        <= datetime.now(timezone.utc) - timedelta(hours=24)
                    )
                    if observation is not None:
                        observed_ids.update(
                            model.remote_model_id for model in observation.membership
                        )
                    catalog_ids = (
                        {
                            *fallback_ids,
                            *(model.remote_model_id for model in persisted_models),
                            *observed_ids,
                        }
                        if membership is None
                        else set(membership)
                    )
                    catalog_count = len(catalog_ids)
                    enabled_count = sum(
                        model.enabled
                        and model.remote_model_id not in deprecated_ids
                        and (membership is None or model.remote_model_id in membership)
                        for model in persisted_models
                    )
                except ConflictError as exc:
                    catalog_error = str(exc)
                    catalog_refresh_required = descriptor.supports_live_discovery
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
                    enabled_model_count=enabled_count,
                    catalog_model_count=catalog_count,
                    catalog_error=catalog_error,
                    catalog_refresh_required=catalog_refresh_required,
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
        candidate_base_url = self._candidate_connection_base_url(
            provider_slug, payload.base_url_override
        )
        connection = await self._connection_or_none(provider_slug, with_secret=False)
        candidate_api_key = ApiKeySecret(payload.api_key.get_secret_value())
        identity_changed = True
        candidate_ciphertext = self._secrets().seal(candidate_api_key).storage_value()
        capability_updates: tuple[tuple[LlmProviderModel, ModelCapabilities], ...] = ()
        if (
            identity_changed
            and provider_descriptor(provider_slug).supports_manual_models
        ):
            capability_updates = await self._revalidate_enabled_manual_models(
                provider_slug=provider_slug,
                base_url=candidate_base_url,
                api_key=candidate_api_key,
                connection_ciphertext=candidate_ciphertext,
            )
        if connection is None:
            connection = LlmProviderConnection(provider_slug=provider_slug)
            self.session.add(connection)
        connection.base_url_override = payload.base_url_override
        connection.api_key_ciphertext = candidate_ciphertext
        connection.enabled = payload.enabled
        if identity_changed:
            connection.discovery_overlay_json = None
            await self._invalidate_nonmanual_model_capabilities(provider_slug)
        for model, capabilities in capability_updates:
            self._synchronize_model_capabilities(model, capabilities)
        await self.session.commit()
        return self._connection_status(provider, connection)

    async def update_connection(
        self, provider_slug: str, payload: ConnectionUpdate
    ) -> ConnectionStatusRead:
        provider = await self._provider(provider_slug)
        connection = await self.get_connection(provider_slug, with_secret=True)
        capability_updates: tuple[tuple[LlmProviderModel, ModelCapabilities], ...] = ()
        identity_changed = False
        if "base_url_override" in payload.model_fields_set:
            candidate_base_url = self._candidate_connection_base_url(
                provider_slug, payload.base_url_override
            )
            identity_changed = candidate_base_url != durable_effective_base_url(
                provider.slug,
                connection.base_url_override,
            )
            if (
                identity_changed
                and provider_descriptor(provider_slug).supports_manual_models
            ):
                if candidate_base_url is None:
                    raise UnprocessableEntityError(
                        "Enabled manual models require a stored base API URL."
                    )
                capability_updates = await self._revalidate_enabled_manual_models(
                    provider_slug=provider_slug,
                    base_url=candidate_base_url,
                    api_key=self._open_connection_secret(connection),
                    connection_ciphertext=connection.api_key_ciphertext,
                )
            connection.base_url_override = payload.base_url_override
        if payload.enabled is not None:
            connection.enabled = payload.enabled
        if identity_changed:
            connection.discovery_overlay_json = None
            await self._invalidate_nonmanual_model_capabilities(provider_slug)
        for model, capabilities in capability_updates:
            self._synchronize_model_capabilities(model, capabilities)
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

        observation = _current_discovery_observation(connection.discovery_overlay_json)
        overlay = _decode_discovery_overlay(connection.discovery_overlay_json)
        overlay_by_id = {
            admission.model.remote_model_id: admission for admission in overlay
        }
        observed_models_by_id = {
            model.remote_model_id: model
            for model in (() if observation is None else observation.membership)
        }
        observed_models_by_id.update(
            {admission.model.remote_model_id: admission.model for admission in overlay}
        )
        descriptor = provider_descriptor(provider_slug)
        live_model_ids = _authoritative_live_model_ids(
            descriptor, connection.discovery_overlay_json
        )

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
        snapshot = litellm_catalog_snapshot()
        if live_model_ids is not None:
            rows = [row for row in rows if row.remote_model_id in live_model_ids]
        elif descriptor.catalog_strategy != "manual":
            rows = [
                row
                for row in rows
                if snapshot.find_model(
                    provider_slug,
                    row.remote_model_id,
                    include_deprecated=True,
                )
                is not None
            ]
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
        if live_model_ids is None:
            baseline = list(snapshot.models_for_provider(provider_slug))
            for deprecated in snapshot.models_for_provider(
                provider_slug, include_deprecated=True
            ):
                if deprecated.deprecated and (
                    deprecated.remote_model_id in persisted_by_id
                    or deprecated.remote_model_id in selected_ids
                ):
                    baseline.append(deprecated)
        else:
            baseline = [
                item
                for item in snapshot.models_for_provider(
                    provider_slug, include_deprecated=True
                )
                if item.remote_model_id in live_model_ids
            ]
        baseline_by_id = {item.remote_model_id: item for item in baseline}
        entries = [
            _CatalogEntry(
                item,
                persisted_by_id.get(item.remote_model_id),
                observed_models_by_id.get(item.remote_model_id),
                overlay_by_id.get(item.remote_model_id),
            )
            for item in baseline_by_id.values()
        ]
        entries.extend(
            _CatalogEntry(
                None,
                row,
                observed_models_by_id.get(row.remote_model_id),
                overlay_by_id.get(row.remote_model_id),
            )
            for row in rows
            if row.remote_model_id not in baseline_by_id
        )
        existing_ids = {entry.remote_model_id for entry in entries}
        entries.extend(
            _CatalogEntry(None, None, observed_model, overlay_by_id.get(model_id))
            for model_id, observed_model in observed_models_by_id.items()
            if model_id not in existing_ids
        )
        normalized_query = (query or "").strip().casefold()
        if normalized_query:
            entries = [
                entry
                for entry in entries
                if normalized_query in entry.display_name.casefold()
                or normalized_query in entry.remote_model_id.casefold()
            ]
        prioritized_model_ids = prioritized_model_ids_for_endpoint(
            provider_slug,
            durable_effective_base_url(
                provider_slug,
                connection.base_url_override,
            ),
        )
        priority_by_id = {
            model_id.casefold(): index
            for index, model_id in enumerate(prioritized_model_ids)
        }
        entries.sort(
            key=lambda entry: (
                priority_by_id.get(
                    entry.remote_model_id.casefold(), len(priority_by_id)
                ),
                entry.display_name.casefold(),
                entry.remote_model_id,
            )
        )
        total = len(entries)
        page = entries[offset : offset + limit]
        model_ids = tuple(entry.remote_model_id for entry in page)
        preferences = await self._model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=model_ids,
        )
        return CatalogRead(
            models=[
                self._catalog_model_read(
                    entry.catalog_model,
                    entry.persisted_model,
                    observed_model=entry.observed_model,
                    context=self._model_context_read(
                        preferences.get(model_id)
                        or self._new_model_context_preference(
                            provider_slug=provider_slug,
                            remote_model_id=model_id,
                        )
                    ),
                    catalog_revision=snapshot.revision,
                    capabilities=self._current_model_capabilities_or_none(
                        provider_slug=provider_slug,
                        remote_model_id=model_id,
                        catalog_model=entry.catalog_model,
                        catalog_revision=snapshot.revision,
                        persisted_model=entry.persisted_model,
                        discovered=entry.discovered,
                        connection=connection,
                    ),
                )
                for entry, model_id in zip(page, model_ids, strict=True)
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
        connection = await self.get_connection(provider_slug, with_secret=True)
        self._require_manual_catalog(provider, connection)
        base_url = durable_effective_base_url(
            provider.slug,
            connection.base_url_override,
        )
        if base_url is None:
            raise ConflictError("The provider connection does not have a base URL.")
        key = (provider_slug, payload.remote_model_id)
        model = await self.session.get(LlmProviderModel, key)
        if model is not None and model.discovery_source == "manual":
            raise ConflictError("This model already exists for the provider.")
        api_protocol = await self._resolve_admission_protocol(
            provider_slug=provider_slug,
            remote_model_id=payload.remote_model_id,
            base_url=base_url,
            api_key=self._open_connection_secret(connection),
        )
        capabilities = _protocol_capabilities(
            provider_slug=provider_slug,
            remote_model_id=payload.remote_model_id,
            protocol=api_protocol,
            source_kind="manual_validation",
            source_revision=manual_capability_source_revision(
                provider_slug=provider_slug,
                remote_model_id=payload.remote_model_id,
                protocol=api_protocol,
                connection_identity=connection_capability_identity(
                    provider_slug=provider_slug,
                    effective_base_url=base_url,
                    credential_ciphertext=connection.api_key_ciphertext,
                ),
            ),
        )
        if model is None:
            model = LlmProviderModel(
                provider_slug=provider_slug,
                remote_model_id=payload.remote_model_id,
                capability_hints=encode_model_capabilities(capabilities),
            )
            self.session.add(model)
        model.display_name = payload.display_name or payload.remote_model_id
        self._synchronize_model_capabilities(model, capabilities)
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
        return self._model_read(
            model,
            connection=connection,
            context=self._model_context_read(preference),
        )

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
                if observed.model.remote_model_id == admitted_id
            ),
            None,
        )
        observation = _current_discovery_observation(connection.discovery_overlay_json)
        observed_model = next(
            (
                observed
                for observed in (() if observation is None else observation.membership)
                if observed.remote_model_id == admitted_id
            ),
            None,
        )
        descriptor = provider_descriptor(provider_slug)
        live_model_ids = _authoritative_live_model_ids(
            descriptor, connection.discovery_overlay_json
        )
        if (live_model_ids is not None and admitted_id not in live_model_ids) or (
            descriptor.catalog_strategy != "manual"
            and live_model_ids is None
            and catalog_model is None
        ):
            raise NotFoundError("LLM model was not found in the live provider catalog.")
        if catalog_model is not None and catalog_model.deprecated:
            if model is None or not model.enabled:
                raise ConflictError("Deprecated models cannot be newly enabled.")
        if (
            catalog_model is None
            and model is None
            and discovered is None
            and observed_model is None
        ):
            raise NotFoundError("LLM model was not found in the provider catalog.")
        if (
            model is not None
            and model.discovery_source == "manual"
            and not model.enabled
        ):
            base_url = durable_effective_base_url(
                provider.slug,
                connection.base_url_override,
            )
            if base_url is None:
                raise ConflictError("The provider connection does not have a base URL.")
            protocol = await self._resolve_admission_protocol(
                provider_slug=provider_slug,
                remote_model_id=admitted_id,
                base_url=base_url,
                api_key=self._open_connection_secret(connection),
            )
            capabilities = _protocol_capabilities(
                provider_slug=provider_slug,
                remote_model_id=admitted_id,
                protocol=protocol,
                source_kind="manual_validation",
                source_revision=manual_capability_source_revision(
                    provider_slug=provider_slug,
                    remote_model_id=admitted_id,
                    protocol=protocol,
                    connection_identity=connection_capability_identity(
                        provider_slug=provider_slug,
                        effective_base_url=base_url,
                        credential_ciphertext=connection.api_key_ciphertext,
                    ),
                ),
            )
        else:
            capabilities = self._current_model_capabilities(
                provider_slug=provider_slug,
                remote_model_id=admitted_id,
                catalog_model=catalog_model,
                catalog_revision=snapshot.revision,
                persisted_model=model,
                discovered=discovered,
                connection=connection,
            )
        if model is None:
            display_name = (
                catalog_model.display_name
                if catalog_model is not None
                else cast(DiscoveredModel, observed_model).display_name
            )
            model = LlmProviderModel(
                provider_slug=provider_slug,
                remote_model_id=admitted_id,
                display_name=display_name,
                api_protocol=capabilities.preferred_protocol,
                capability_hints=encode_model_capabilities(capabilities),
                discovery_source=("litellm" if catalog_model is not None else "remote"),
                enabled=True,
            )
            self.session.add(model)
        else:
            if model.discovery_source != "manual" or not model.enabled:
                self._synchronize_model_capabilities(model, capabilities)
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
            if model.discovery_source != "manual":
                self._synchronize_model_capabilities(model, capabilities)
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
            capabilities=capabilities,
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
        discovered_by_provider: dict[str, dict[str, _DiscoveredModelAdmission]] = {}
        membership_by_provider: dict[str, frozenset[str] | None] = {}
        for provider_slug in routable_provider_slugs:
            connection = connections_by_slug[provider_slug]
            descriptor = provider_descriptor(provider_slug)
            try:
                discovered_by_provider[provider_slug] = {
                    admission.model.remote_model_id: admission
                    for admission in _decode_discovery_overlay(
                        connection.discovery_overlay_json
                    )
                }
                live_model_ids = _authoritative_live_model_ids(
                    descriptor,
                    connection.discovery_overlay_json,
                )
            except ConflictError:
                continue
            membership_by_provider[provider_slug] = (
                live_model_ids
                if live_model_ids is not None
                else (
                    None
                    if descriptor.catalog_strategy == "manual"
                    else frozenset(
                        item.remote_model_id
                        for item in snapshot.models_for_provider(
                            provider_slug,
                            include_deprecated=True,
                        )
                    )
                )
            )

        options: list[RouteOptionRead] = []
        for model in rows:
            if model.provider_slug not in membership_by_provider:
                continue
            membership = membership_by_provider[model.provider_slug]
            if membership is not None and model.remote_model_id not in membership:
                continue
            catalog_model = snapshot.find_model(
                model.provider_slug,
                model.remote_model_id,
                include_deprecated=True,
            )
            if catalog_model is not None and catalog_model.deprecated:
                continue
            try:
                capabilities = self._current_model_capabilities(
                    provider_slug=model.provider_slug,
                    remote_model_id=model.remote_model_id,
                    catalog_model=catalog_model,
                    catalog_revision=snapshot.revision,
                    persisted_model=model,
                    discovered=discovered_by_provider.get(model.provider_slug, {}).get(
                        model.remote_model_id
                    ),
                    connection=connections_by_slug[model.provider_slug],
                )
            except ConflictError:
                continue
            reasoning_control = capabilities.reasoning_control
            options.append(
                RouteOptionRead(
                    provider_slug=model.provider_slug,
                    provider_display_name=provider_descriptor(
                        model.provider_slug
                    ).display_name,
                    remote_model_id=model.remote_model_id,
                    model_display_name=model.display_name,
                    api_protocol=capabilities.preferred_protocol,
                    supported_protocols=list(capabilities.supported_protocols),
                    preferred_protocol=capabilities.preferred_protocol,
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
        connection = await self.get_connection(provider_slug, with_secret=True)
        self._require_manual_catalog(provider, connection)
        model = await self.session.get(
            LlmProviderModel,
            (provider_slug, admit_remote_model_id(remote_model_id)),
        )
        if model is None or model.discovery_source != "manual":
            raise NotFoundError("Manual LLM model was not found for this provider.")
        if payload.display_name is not None:
            model.display_name = payload.display_name
        await self._insert_missing_model_context_preferences(
            provider_slug=provider_slug,
            remote_model_ids=(model.remote_model_id,),
        )
        preference = await self._required_model_context_preference(
            provider_slug,
            model.remote_model_id,
        )
        await self.session.commit()
        return self._model_read(
            model,
            connection=connection,
            context=self._model_context_read(preference),
        )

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
        base_url = durable_effective_base_url(
            provider.slug,
            connection.base_url_override,
        )
        if base_url is None:
            raise UnprocessableEntityError(
                "Connection requires a base URL for discovery."
            )
        connection_identity = (
            connection.api_key_ciphertext,
            base_url,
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
            observation = self._prepare_discovered_models(provider_slug, discovered)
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
                observation,
                expected_connection_identity=connection_identity,
            )
        except Exception:
            await self.session.rollback()
            raise
        return await self.list_models(provider_slug)

    async def _replace_catalog(
        self,
        provider_slug: str,
        observation: _DiscoveryObservation,
        *,
        expected_connection_identity: tuple[str, str, bool],
    ) -> None:
        ciphertext, expected_base_url, enabled = expected_connection_identity
        prepared = observation.capabilities
        connection = await self.session.scalar(
            select(LlmProviderConnection)
            .where(LlmProviderConnection.provider_slug == provider_slug)
            .options(undefer(LlmProviderConnection.api_key_ciphertext))
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if (
            connection is None
            or connection.api_key_ciphertext != ciphertext
            or connection.enabled != enabled
            or durable_effective_base_url(
                provider_slug,
                connection.base_url_override,
            )
            != expected_base_url
        ):
            await self.session.rollback()
            raise ConflictError(
                "The provider connection changed during model discovery."
            )
        connection.discovery_overlay_json = _encode_discovery_overlay(observation)
        capabilities_by_model_id = {
            admission.model.remote_model_id: admission.capabilities
            for admission in prepared
        }
        refreshed_model_ids = {
            *capabilities_by_model_id,
            *observation.unsupported_model_ids,
        }
        if refreshed_model_ids:
            models = list(
                (
                    await self.session.scalars(
                        select(LlmProviderModel).where(
                            LlmProviderModel.provider_slug == provider_slug,
                            LlmProviderModel.discovery_source != "manual",
                            LlmProviderModel.remote_model_id.in_(refreshed_model_ids),
                        )
                    )
                ).all()
            )
            for model in models:
                if model.remote_model_id in observation.unsupported_model_ids:
                    model.capability_hints = {
                        "schema_version": 1,
                        "reasoning_control": None,
                    }
                    continue
                capabilities = capabilities_by_model_id[model.remote_model_id]
                self._synchronize_model_capabilities(model, capabilities)
        await self.session.commit()

    def _prepare_discovered_models(
        self,
        provider_slug: str,
        discovered: tuple[DiscoveredModel, ...],
    ) -> _DiscoveryObservation:
        if not isinstance(discovered, tuple):
            raise ValueError("model discovery must return a complete tuple")
        if len(discovered) > 1_000:
            raise ValueError("model discovery returned too many model identities")
        seen: set[str] = set()
        membership: list[DiscoveredModel] = []
        prepared: list[_DiscoveredModelAdmission] = []
        unsupported_model_ids: set[str] = set()
        snapshot = litellm_catalog_snapshot()
        for item in discovered:
            remote_model_id = admit_remote_model_id(item.remote_model_id)
            if remote_model_id in seen:
                raise ValueError("model discovery returned duplicate model IDs")
            seen.add(remote_model_id)
            if not isinstance(item.display_name, str) or not item.display_name.strip():
                raise ValueError("model discovery returned an invalid display name")
            if len(item.display_name) > 512:
                raise ValueError("model discovery returned an invalid display name")
            member = DiscoveredModel(
                remote_model_id=remote_model_id,
                display_name=item.display_name.strip(),
            )
            membership.append(member)
            if item.published_capabilities_unsupported:
                unsupported_model_ids.add(remote_model_id)
                continue
            if snapshot.explicitly_unsupported(provider_slug, remote_model_id):
                unsupported_model_ids.add(remote_model_id)
                continue
            catalog_model = snapshot.find_model(
                provider_slug,
                remote_model_id,
                include_deprecated=True,
            )
            try:
                capabilities = self._capabilities_for_discovered_model(
                    provider_slug=provider_slug,
                    item=item,
                    catalog_model=catalog_model,
                    catalog_revision=snapshot.revision,
                )
            except (ProtocolResolutionError, ValueError):
                continue
            prepared.append(
                _DiscoveredModelAdmission(
                    model=member,
                    capabilities=capabilities,
                )
            )
        return _DiscoveryObservation(
            tuple(membership),
            tuple(prepared),
            frozenset(unsupported_model_ids),
            datetime.now(timezone.utc),
        )

    def _capabilities_for_discovered_model(
        self,
        *,
        provider_slug: str,
        item: DiscoveredModel,
        catalog_model: CatalogModel | None,
        catalog_revision: str,
    ) -> ModelCapabilities:
        reasoning_control = reasoning_control_for_model(
            provider_slug=provider_slug,
            remote_model_id=item.remote_model_id,
            capability_hints=item.provider_reasoning_hints,
        )
        discovered = _published_capability_fact(
            provider_slug=provider_slug,
            item=item,
            reasoning_control=reasoning_control,
        )
        provider_policy = provider_policy_capability_fact(
            provider_slug=provider_slug,
            reasoning_control=(None if discovered is not None else reasoning_control),
        )
        bundled = bundled_capability_fact(
            protocol=None if catalog_model is None else catalog_model.api_protocol,
            catalog_revision=catalog_revision,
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
        provisional = provisional_chat_capability_fact(
            provider_slug=provider_slug,
            reasoning_control=reasoning_control,
        )
        resolved = resolve_current_model_capabilities(provisional=provisional)
        if resolved is None:
            raise ProtocolResolutionError(
                "The provider catalog does not identify a supported API protocol for "
                "this model. Refresh the provider catalog or choose another model."
            )
        return resolved

    async def _resolve_admission_protocol(
        self,
        *,
        provider_slug: str,
        remote_model_id: str,
        base_url: str,
        api_key: ApiKeySecret,
        catalog_protocol: ApiProtocol | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> ApiProtocol:
        owned_client = client is None and self.client is None
        protocol_client = client or self.client or httpx.AsyncClient(timeout=10)
        try:
            return await resolve_model_api_protocol(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                base_url=base_url,
                api_key=api_key,
                client=protocol_client,
                catalog_protocol=catalog_protocol,
            )
        except ProtocolResolutionError as exc:
            raise UnprocessableEntityError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise UnprocessableEntityError(
                "The model's API protocol could not be verified. Check the provider "
                "connection and try again."
            ) from exc
        finally:
            if owned_client:
                await protocol_client.aclose()

    @staticmethod
    def _synchronize_model_capabilities(
        model: LlmProviderModel, capabilities: ModelCapabilities
    ) -> None:
        """Replace both denormalized cache fields as one unit of work."""

        model.api_protocol = capabilities.preferred_protocol
        model.capability_hints = encode_model_capabilities(capabilities)

    @staticmethod
    def _current_model_capabilities(
        *,
        provider_slug: str,
        remote_model_id: str,
        catalog_model: CatalogModel | None,
        catalog_revision: str,
        persisted_model: LlmProviderModel | None,
        discovered: _DiscoveredModelAdmission | None,
        connection: LlmProviderConnection | None,
    ) -> ModelCapabilities:
        observation = (
            None
            if connection is None
            else _current_discovery_observation(connection.discovery_overlay_json)
        )
        if (
            observation is not None
            and remote_model_id in observation.unsupported_model_ids
        ):
            raise ConflictError(
                "Current model capability metadata is unavailable; refresh the catalog."
            )
        if persisted_model is not None and persisted_model.discovery_source == "manual":
            cached = cached_model_capabilities(
                persisted_model.capability_hints,
                mirrored_protocol=persisted_model.api_protocol,
            )
            effective_base_url = (
                None
                if connection is None
                else durable_effective_base_url(
                    provider_slug,
                    connection.base_url_override,
                )
            )
            manual = (
                None
                if connection is None or effective_base_url is None
                else validated_manual_capabilities(
                    cached,
                    provider_slug=provider_slug,
                    remote_model_id=remote_model_id,
                    connection_identity=connection_capability_identity(
                        provider_slug=provider_slug,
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
        if litellm_catalog_snapshot().explicitly_unsupported(
            provider_slug,
            remote_model_id,
        ):
            raise ConflictError(
                "Current model capability metadata is unavailable; refresh the catalog."
            )
        bundled = None
        if catalog_model is not None:
            bundled = bundled_capability_fact(
                protocol=catalog_model.api_protocol,
                catalog_revision=catalog_revision,
                reasoning_control=reasoning_control_for_model(
                    provider_slug=provider_slug,
                    remote_model_id=remote_model_id,
                    capability_hints={},
                ),
            )
        resolved = resolve_current_model_capabilities(
            discovered=(None if discovered is None else discovered.capabilities),
            provider_policy=provider_policy_capability_fact(
                provider_slug=provider_slug
            ),
            bundled=bundled,
        )
        if resolved is not None:
            return resolved
        raise ConflictError(
            "Current model capability metadata is unavailable; refresh the catalog."
        )

    @staticmethod
    def _current_model_capabilities_or_none(
        *,
        provider_slug: str,
        remote_model_id: str,
        catalog_model: CatalogModel | None,
        catalog_revision: str,
        persisted_model: LlmProviderModel | None,
        discovered: _DiscoveredModelAdmission | None,
        connection: LlmProviderConnection | None,
    ) -> ModelCapabilities | None:
        try:
            return LlmRegistryService._current_model_capabilities(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                catalog_model=catalog_model,
                catalog_revision=catalog_revision,
                persisted_model=persisted_model,
                discovered=discovered,
                connection=connection,
            )
        except ConflictError:
            return None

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

    @staticmethod
    def _candidate_connection_base_url(
        provider_slug: str, base_url_override: str | None
    ) -> str | None:
        descriptor = provider_descriptor(provider_slug)
        candidate = durable_effective_base_url(provider_slug, base_url_override)
        if candidate is None and provider_slug == "opencode":
            raise UnprocessableEntityError(
                f"{descriptor.display_name} requires a base API URL."
            )
        return candidate

    async def _revalidate_enabled_manual_models(
        self,
        *,
        provider_slug: str,
        base_url: str | None,
        api_key: ApiKeySecret,
        connection_ciphertext: str,
    ) -> tuple[tuple[LlmProviderModel, ModelCapabilities], ...]:
        models = tuple(
            (
                await self.session.scalars(
                    select(LlmProviderModel)
                    .where(
                        LlmProviderModel.provider_slug == provider_slug,
                        LlmProviderModel.discovery_source == "manual",
                        LlmProviderModel.enabled.is_(True),
                    )
                    .order_by(LlmProviderModel.remote_model_id)
                    .limit(_MAX_MANUAL_PROTOCOL_VALIDATIONS + 1)
                )
            ).all()
        )
        if len(models) > _MAX_MANUAL_PROTOCOL_VALIDATIONS:
            raise UnprocessableEntityError(
                "Too many enabled manual models to validate in one connection update."
            )
        if not models:
            return ()
        if base_url is None:
            raise UnprocessableEntityError(
                "Enabled manual models require a stored base API URL."
            )
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=10)
        try:
            validated: list[tuple[LlmProviderModel, ModelCapabilities]] = []
            for model in models:
                protocol = await self._resolve_admission_protocol(
                    provider_slug=provider_slug,
                    remote_model_id=model.remote_model_id,
                    base_url=base_url,
                    api_key=api_key,
                    client=client,
                )
                validated.append(
                    (
                        model,
                        _protocol_capabilities(
                            provider_slug=provider_slug,
                            remote_model_id=model.remote_model_id,
                            protocol=protocol,
                            source_kind="manual_validation",
                            source_revision=manual_capability_source_revision(
                                provider_slug=provider_slug,
                                remote_model_id=model.remote_model_id,
                                protocol=protocol,
                                connection_identity=connection_capability_identity(
                                    provider_slug=provider_slug,
                                    effective_base_url=base_url,
                                    credential_ciphertext=connection_ciphertext,
                                ),
                            ),
                        ),
                    )
                )
            return tuple(validated)
        finally:
            if owned_client:
                await client.aclose()

    async def _invalidate_nonmanual_model_capabilities(
        self, provider_slug: str
    ) -> None:
        """Discard connection-derived facts while retaining durable user state."""

        await self.session.execute(
            update(LlmProviderModel)
            .where(
                LlmProviderModel.provider_slug == provider_slug,
                LlmProviderModel.discovery_source != "manual",
            )
            .values(
                capability_hints={
                    "schema_version": 1,
                    "reasoning_control": None,
                }
            )
        )

    def _connection_status(
        self,
        provider: LlmProvider,
        connection: LlmProviderConnection,
    ) -> ConnectionStatusRead:
        return ConnectionStatusRead(
            base_url_override=connection.base_url_override,
            enabled=connection.enabled,
            configured=(
                self._has_valid_secret(connection)
                and durable_effective_base_url(
                    provider.slug,
                    connection.base_url_override,
                )
                is not None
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
    def _model_read(
        model: LlmProviderModel,
        *,
        connection: LlmProviderConnection,
        context: ModelContextRead,
    ) -> ModelRead:
        capabilities = LlmRegistryService._current_model_capabilities(
            provider_slug=model.provider_slug,
            remote_model_id=model.remote_model_id,
            catalog_model=None,
            catalog_revision=litellm_catalog_snapshot().revision,
            persisted_model=model,
            discovered=None,
            connection=connection,
        )
        return LlmRegistryService._catalog_model_read(
            None,
            model,
            context=context,
            catalog_revision=litellm_catalog_snapshot().revision,
            capabilities=capabilities,
        )

    @staticmethod
    def _catalog_model_read(
        catalog_model: CatalogModel | None,
        model: LlmProviderModel | None,
        *,
        context: ModelContextRead,
        catalog_revision: str,
        capabilities: ModelCapabilities | None,
        observed_model: DiscoveredModel | None = None,
    ) -> ModelRead:
        if catalog_model is None and model is None and observed_model is None:
            raise RuntimeError("catalog projection requires one model identity")
        remote_model_id = (
            model.remote_model_id
            if model is not None
            else (
                catalog_model.remote_model_id
                if catalog_model is not None
                else cast(DiscoveredModel, observed_model).remote_model_id
            )
        )
        display_name = (
            model.display_name
            if model is not None
            else (
                catalog_model.display_name
                if catalog_model is not None
                else cast(DiscoveredModel, observed_model).display_name
            )
        )
        reasoning_control = (
            None if capabilities is None else capabilities.reasoning_control
        )
        return ModelRead(
            remote_model_id=remote_model_id,
            display_name=display_name,
            api_protocol=(
                None if capabilities is None else capabilities.preferred_protocol
            ),
            supported_protocols=(
                [] if capabilities is None else list(capabilities.supported_protocols)
            ),
            preferred_protocol=(
                None if capabilities is None else capabilities.preferred_protocol
            ),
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
                    "manual"
                    if model is not None and model.discovery_source == "manual"
                    else "discovery"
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


def _protocol_capabilities(
    *,
    provider_slug: str,
    remote_model_id: str,
    protocol: ApiProtocol,
    source_kind: CapabilitySourceKind,
    source_revision: str,
    provider_hints: dict[str, object] | None = None,
) -> ModelCapabilities:
    return protocol_capability_fact(
        protocol=protocol,
        reasoning_control=reasoning_control_for_model(
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
            capability_hints=provider_hints or {},
        ),
        source=CapabilitySourceRef(source_kind, source_revision),
    )


def _published_capability_fact(
    *,
    provider_slug: str,
    item: DiscoveredModel,
    reasoning_control: ModelReasoningControl | None,
) -> ModelCapabilities | None:
    published = item.published_capabilities
    remote_protocol = item.published_api_protocol
    if published is None and remote_protocol is None:
        return None
    sources = [] if published is None else list(published.sources)
    protocols: list[ApiProtocol] = (
        [] if published is None else list(published.supported_protocols)
    )
    preferred = (
        remote_protocol
        if remote_protocol is not None
        else cast(ModelCapabilities, published).preferred_protocol
    )
    if remote_protocol is not None:
        protocols.append(remote_protocol)
        sources.append(
            CapabilitySourceRef(
                "remote",
                stable_capability_source_revision(
                    "remote-model-v1",
                    {
                        "provider_slug": provider_slug,
                        "remote_model_id": item.remote_model_id,
                        "protocol": remote_protocol,
                    },
                ),
            )
        )
    effective_reasoning = (
        published.reasoning_control
        if published is not None and published.reasoning_control is not None
        else reasoning_control
    )
    if effective_reasoning is not None and (
        published is None or published.reasoning_control is None
    ):
        sources.append(
            CapabilitySourceRef(
                "remote",
                stable_capability_source_revision(
                    "remote-reasoning-v1",
                    {
                        "provider_slug": provider_slug,
                        "remote_model_id": item.remote_model_id,
                        "reasoning_control": {
                            "kind": effective_reasoning.kind,
                            "options": list(effective_reasoning.options),
                            "default": effective_reasoning.default,
                        },
                    },
                ),
            )
        )
    return build_model_capabilities(
        supported_protocols=protocols,
        preferred_protocol=preferred,
        reasoning_control=effective_reasoning,
        sources=sources,
    )
