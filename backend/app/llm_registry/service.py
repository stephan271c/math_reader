"""Application service for registry CRUD and transactional model discovery."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import httpx
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)
from app.llm_registry.contracts import DiscoveryCredential, ModelDiscoveryAdapter
from app.llm_registry.discovery import UnsupportedDiscoveryError, adapters
from app.llm_registry.models import (
    LlmCredential,
    LlmCredentialModelAvailability,
    LlmProvider,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.schemas import (
    CatalogRead,
    CredentialCreate,
    CredentialStatusRead,
    CredentialUpdate,
    ManualModelCreate,
    ManualModelUpdate,
    ModelRead,
    LlmRouteRefSchema,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.task_routing import (
    LlmRouteRef,
    LlmTaskKind,
    ResolvedLlmRoute,
)
from app.core.config import Settings
from app.ingestion.models import ExtractionPipelineConfigRecord
from doc_processing.llm_io.reasoning import validate_reasoning_effort


_CREDENTIAL_LABEL_CONSTRAINT = "uq_llm_credentials_provider_label"
_CREDENTIAL_REFERENCE_CONSTRAINTS = {
    "fk_extraction_pipeline_configs_registry_credential",
    "llm_task_selections_provider_id_credential_id_fkey",
}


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

    async def list_credentials(self, provider_id: UUID) -> list[CredentialStatusRead]:
        await self._provider(provider_id)
        rows = (
            await self.session.scalars(
                select(LlmCredential)
                .options(undefer(LlmCredential.secret_json))
                .where(LlmCredential.provider_id == provider_id)
                .order_by(LlmCredential.label, LlmCredential.id)
            )
        ).all()
        return [self._credential_status(row) for row in rows]

    async def create_credential(
        self, provider_id: UUID, payload: CredentialCreate
    ) -> CredentialStatusRead:
        await self._provider(provider_id)
        secret = {
            key: value.get_secret_value() for key, value in payload.secret_json.items()
        }
        if not _is_supported_credential(payload.authentication_kind, secret):
            raise UnprocessableEntityError(
                "Credential authentication material is incomplete."
            )
        record = LlmCredential(
            provider_id=provider_id,
            label=payload.label,
            base_url_override=payload.base_url_override,
            authentication_kind=payload.authentication_kind,
            secret_json=secret,
        )
        self.session.add(record)
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            if _is_credential_label_conflict(exc):
                raise ConflictError(
                    "A credential with this label already exists."
                ) from exc
            raise
        return self._credential_status(record)

    async def get_credential(
        self, provider_id: UUID, credential_id: UUID, *, with_secret: bool = False
    ) -> LlmCredential:
        query = select(LlmCredential).where(
            LlmCredential.provider_id == provider_id, LlmCredential.id == credential_id
        )
        if with_secret:
            query = query.options(undefer(LlmCredential.secret_json))
        record = await self.session.scalar(query)
        if record is None:
            raise NotFoundError("LLM credential was not found.")
        return record

    async def get_credential_status(
        self, provider_id: UUID, credential_id: UUID
    ) -> CredentialStatusRead:
        return self._credential_status(
            await self.get_credential(provider_id, credential_id, with_secret=True)
        )

    async def update_credential(
        self, provider_id: UUID, credential_id: UUID, payload: CredentialUpdate
    ) -> CredentialStatusRead:
        record = await self.get_credential(provider_id, credential_id, with_secret=True)
        if payload.label is not None:
            record.label = payload.label
        if payload.enabled is not None:
            record.enabled = payload.enabled
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            if _is_credential_label_conflict(exc):
                raise ConflictError(
                    "A credential with this label already exists."
                ) from exc
            raise
        return self._credential_status(record)

    async def delete_credential(self, provider_id: UUID, credential_id: UUID) -> None:
        record = await self.get_credential(provider_id, credential_id)
        if await self._credential_is_referenced(provider_id, credential_id):
            raise ConflictError(
                "The credential cannot be deleted while it is still referenced."
            )
        await self.session.delete(record)
        try:
            await self.session.commit()
        except IntegrityError as exc:
            await self.session.rollback()
            if _integrity_constraint_name(exc) in _CREDENTIAL_REFERENCE_CONSTRAINTS:
                raise ConflictError(
                    "The credential cannot be deleted while it is still referenced."
                ) from exc
            raise

    async def list_models(self, provider_id: UUID, credential_id: UUID) -> CatalogRead:
        await self.get_credential(provider_id, credential_id)
        rows = (
            await self.session.execute(
                select(LlmProviderModel, LlmCredentialModelAvailability)
                .join(
                    LlmCredentialModelAvailability,
                    (
                        LlmCredentialModelAvailability.provider_id
                        == LlmProviderModel.provider_id
                    )
                    & (LlmCredentialModelAvailability.model_id == LlmProviderModel.id),
                )
                .where(
                    LlmProviderModel.provider_id == provider_id,
                    LlmCredentialModelAvailability.credential_id == credential_id,
                )
                .order_by(LlmProviderModel.display_name, LlmProviderModel.id)
            )
        ).all()
        return CatalogRead(
            provider_id=provider_id,
            credential_id=credential_id,
            models=[
                ModelRead(
                    id=model.id,
                    provider_id=model.provider_id,
                    credential_id=credential_id,
                    remote_model_id=model.remote_model_id,
                    display_name=model.display_name,
                    capability_hints=model.capability_hints,
                    context_limit=model.context_limit,
                    output_limit=model.output_limit,
                    discovery_source=model.discovery_source,
                    discovered_at=model.discovered_at,
                    enabled=model.enabled,
                    available=availability.available,
                )
                for model, availability in rows
            ],
        )

    async def create_manual_model(
        self,
        provider_id: UUID,
        credential_id: UUID,
        payload: ManualModelCreate,
    ) -> ModelRead:
        provider = await self._provider(provider_id)
        credential = await self.get_credential(provider_id, credential_id)
        self._require_manual_catalog(provider, credential)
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
                enabled=True,
            )
            self.session.add(model)
            await self.session.flush()
        availability = await self.session.get(
            LlmCredentialModelAvailability,
            (provider_id, credential_id, model.id),
        )
        if availability is not None and availability.available:
            raise ConflictError("This model already exists for the credential.")
        model.display_name = payload.display_name or model.display_name
        model.enabled = True
        if availability is None:
            availability = LlmCredentialModelAvailability(
                provider_id=provider_id,
                credential_id=credential_id,
                model_id=model.id,
                available=True,
                source="manual",
                last_seen_at=now,
            )
            self.session.add(availability)
        else:
            availability.available = True
            availability.source = "manual"
            availability.last_seen_at = now
        await self.session.commit()
        return self._model_read(model, availability)

    async def update_manual_model(
        self,
        provider_id: UUID,
        credential_id: UUID,
        model_id: UUID,
        payload: ManualModelUpdate,
    ) -> ModelRead:
        provider = await self._provider(provider_id)
        credential = await self.get_credential(provider_id, credential_id)
        self._require_manual_catalog(provider, credential)
        model = await self.session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == provider_id,
                LlmProviderModel.id == model_id,
            )
        )
        availability = await self.session.get(
            LlmCredentialModelAvailability,
            (provider_id, credential_id, model_id),
        )
        if model is None or availability is None:
            raise NotFoundError("LLM model was not found for this credential.")
        model.display_name = payload.display_name
        await self.session.commit()
        return self._model_read(model, availability)

    async def refresh_models(
        self, provider_id: UUID, credential_id: UUID
    ) -> CatalogRead:
        return await self._discover_models(
            provider_id, credential_id, allow_openai_compatible=False
        )

    async def try_models(self, provider_id: UUID, credential_id: UUID) -> CatalogRead:
        return await self._discover_models(
            provider_id, credential_id, allow_openai_compatible=True
        )

    async def _discover_models(
        self,
        provider_id: UUID,
        credential_id: UUID,
        *,
        allow_openai_compatible: bool,
    ) -> CatalogRead:
        provider = await self._provider(provider_id)
        credential = await self.get_credential(
            provider_id, credential_id, with_secret=True
        )
        if not provider.enabled or not credential.enabled:
            raise ConflictError(
                "Disabled providers or credentials cannot be refreshed."
            )
        compatible_attempt = (
            allow_openai_compatible and provider.slug == "openai-compatible"
        )
        if provider.discovery_capability != "remote" and not compatible_attempt:
            raise UnprocessableEntityError(
                "This provider does not support model discovery."
            )
        base_url = credential.base_url_override or provider.default_base_url
        if not base_url:
            raise UnprocessableEntityError(
                "Credential requires a base URL for discovery."
            )
        adapter = cast(ModelDiscoveryAdapter, adapters()[provider.slug])
        owned_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=30)
        try:
            discovered = await adapter.discover(
                DiscoveryCredential(
                    provider.slug,
                    base_url,
                    credential.authentication_kind,
                    credential.secret_json,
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
            await self._replace_catalog(provider_id, credential_id, discovered)
        except Exception:
            await self.session.rollback()
            raise
        return await self.list_models(provider_id, credential_id)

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
        provider, credential, model, availability = await self._route_records(
            LlmRouteRef(
                provider_id=selection.provider_id,
                credential_id=selection.credential_id,
                model_id=selection.model_id,
            ),
            require_available=False,
        )
        available = bool(
            provider.enabled
            and credential.enabled
            and model.enabled
            and availability is not None
            and availability.available
        )
        return TaskSelectionRead(
            taskKind=task_kind.value,
            source="registry",
            configured=True,
            available=available,
            route=LlmRouteRefSchema(
                providerId=provider.id,
                credentialId=credential.id,
                modelId=model.id,
            ),
            providerDisplayName=provider.display_name,
            credentialLabel=credential.label,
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
            credential_id=payload.credential_id,
            model_id=payload.model_id,
        )
        await self._route_records(route_ref, require_available=True)
        selection = await self.session.get(LlmTaskSelection, task_kind.value)
        if selection is None:
            selection = LlmTaskSelection(task_kind=task_kind.value)
            self.session.add(selection)
        selection.provider_id = route_ref.provider_id
        selection.credential_id = route_ref.credential_id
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
    ) -> ResolvedLlmRoute:
        reasoning_effort: str | None = None
        if route_ref is None:
            selection = await self.session.get(LlmTaskSelection, task_kind.value)
            if selection is None:
                return self._environment_route(task_kind, settings=settings)
            route_ref = LlmRouteRef(
                provider_id=selection.provider_id,
                credential_id=selection.credential_id,
                model_id=selection.model_id,
            )
            reasoning_effort = validate_reasoning_effort(
                selection.options_json.get("reasoning_effort")
            )
        provider, credential, model, _ = await self._route_records(
            route_ref, require_available=True, with_secret=True
        )
        base_url = credential.base_url_override or provider.default_base_url
        if not base_url:
            raise ConflictError("Selected LLM route does not have a base URL.")
        return ResolvedLlmRoute(
            provider_id=provider.id,
            credential_id=credential.id,
            model_id=model.id,
            provider_slug=provider.slug,
            adapter_family=provider.adapter_family,
            remote_model_id=model.remote_model_id,
            base_url=base_url,
            authentication_kind=credential.authentication_kind,
            secret_json=credential.secret_json,
            reasoning_effort=reasoning_effort,
        )

    async def resolve_credential_api_key(
        self,
        *,
        provider_id: UUID,
        credential_id: UUID,
    ) -> str:
        """Resolve only the exact credential secret retained by admitted work."""

        credential = await self.session.scalar(
            select(LlmCredential)
            .options(undefer(LlmCredential.secret_json))
            .where(
                LlmCredential.provider_id == provider_id,
                LlmCredential.id == credential_id,
            )
        )
        if credential is None:
            raise ConflictError(
                "Referenced LLM credential was deleted or does not belong to the "
                "admitted provider."
            )
        if not credential.enabled:
            raise ConflictError("Referenced LLM credential is disabled.")
        if credential.authentication_kind != "api_key":
            raise ConflictError(
                "Referenced LLM credential authentication kind is unsupported."
            )
        secret_json = credential.secret_json
        if not _is_supported_credential(
            credential.authentication_kind,
            secret_json,
        ):
            raise ConflictError("Referenced LLM credential API key is unavailable.")
        return cast(dict[str, str], secret_json)["api_key"]

    async def _route_records(
        self,
        route_ref: LlmRouteRef,
        *,
        require_available: bool,
        with_secret: bool = False,
    ):
        provider = await self._provider(route_ref.provider_id)
        credential = await self.get_credential(
            route_ref.provider_id, route_ref.credential_id, with_secret=with_secret
        )
        model = await self.session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == route_ref.provider_id,
                LlmProviderModel.id == route_ref.model_id,
            )
        )
        if model is None:
            raise NotFoundError("LLM model was not found for this provider.")
        availability = await self.session.get(
            LlmCredentialModelAvailability,
            (route_ref.provider_id, route_ref.credential_id, route_ref.model_id),
        )
        if require_available and not (
            provider.enabled
            and credential.enabled
            and model.enabled
            and availability is not None
            and availability.available
        ):
            raise ConflictError("Selected LLM route is disabled or unavailable.")
        return provider, credential, model, availability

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
            credentialLabel=None,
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
            credential_id=None,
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

    async def _replace_catalog(
        self, provider_id: UUID, credential_id: UUID, discovered: tuple
    ) -> None:
        now = datetime.now(UTC)
        await self.session.execute(
            update(LlmCredentialModelAvailability)
            .where(
                LlmCredentialModelAvailability.provider_id == provider_id,
                LlmCredentialModelAvailability.credential_id == credential_id,
            )
            .values(available=False)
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
                    enabled=True,
                )
                self.session.add(model)
                await self.session.flush()
            else:
                model.display_name = item.display_name
                model.capability_hints = item.capability_hints
                model.context_limit = item.context_limit
                model.output_limit = item.output_limit
                model.discovery_source = "remote"
                model.discovered_at = now
                model.enabled = True
            availability = await self.session.get(
                LlmCredentialModelAvailability, (provider_id, credential_id, model.id)
            )
            if availability is None:
                self.session.add(
                    LlmCredentialModelAvailability(
                        provider_id=provider_id,
                        credential_id=credential_id,
                        model_id=model.id,
                        available=True,
                        source="remote",
                        last_seen_at=now,
                    )
                )
            else:
                availability.available = True
                availability.source = "remote"
                availability.last_seen_at = now
        await self.session.commit()

    async def _provider(self, provider_id: UUID) -> LlmProvider:
        provider = await self.session.get(LlmProvider, provider_id)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _credential_is_referenced(
        self, provider_id: UUID, credential_id: UUID
    ) -> bool:
        task_reference = await self.session.scalar(
            select(LlmTaskSelection.task_kind)
            .where(
                LlmTaskSelection.provider_id == provider_id,
                LlmTaskSelection.credential_id == credential_id,
            )
            .limit(1)
        )
        if task_reference is not None:
            return True
        extraction_reference = await self.session.scalar(
            select(ExtractionPipelineConfigRecord.id)
            .where(
                ExtractionPipelineConfigRecord.provider_id == provider_id,
                ExtractionPipelineConfigRecord.credential_id == credential_id,
            )
            .limit(1)
        )
        return extraction_reference is not None

    @staticmethod
    def _credential_status(record: LlmCredential) -> CredentialStatusRead:
        return CredentialStatusRead(
            id=record.id,
            provider_id=record.provider_id,
            label=record.label,
            base_url_override=record.base_url_override,
            authentication_kind=record.authentication_kind,
            enabled=record.enabled,
            configured=_is_supported_credential(
                record.authentication_kind, record.secret_json
            ),
        )

    @staticmethod
    def _require_manual_catalog(
        provider: LlmProvider, credential: LlmCredential
    ) -> None:
        if provider.discovery_capability != "manual":
            raise UnprocessableEntityError(
                "This provider does not accept manual model entries."
            )
        if not provider.enabled or not credential.enabled:
            raise ConflictError(
                "Disabled providers or credentials cannot add manual models."
            )

    @staticmethod
    def _model_read(
        model: LlmProviderModel,
        availability: LlmCredentialModelAvailability,
    ) -> ModelRead:
        return ModelRead(
            id=model.id,
            provider_id=model.provider_id,
            credential_id=availability.credential_id,
            remote_model_id=model.remote_model_id,
            display_name=model.display_name,
            capability_hints=model.capability_hints,
            context_limit=model.context_limit,
            output_limit=model.output_limit,
            discovery_source=model.discovery_source,
            discovered_at=model.discovered_at,
            enabled=model.enabled,
            available=availability.available,
        )


def _is_supported_credential(authentication_kind: str, secret_json: object) -> bool:
    return (
        authentication_kind == "api_key"
        and isinstance(secret_json, dict)
        and set(secret_json) == {"api_key"}
        and isinstance(secret_json.get("api_key"), str)
        and bool(secret_json["api_key"].strip())
    )


def _integrity_constraint_name(exc: IntegrityError) -> str | None:
    if not isinstance(exc.orig, BaseException):
        return None
    pending: list[BaseException] = [exc.orig]
    visited: set[int] = set()
    for _ in range(8):
        if not pending:
            break
        current = pending.pop(0)
        if id(current) in visited:
            continue
        visited.add(id(current))
        diagnostic = getattr(current, "diag", None)
        for owner in (diagnostic, current):
            name = getattr(owner, "constraint_name", None)
            if isinstance(name, str):
                return name
        for chained in (current.__cause__, current.__context__):
            if isinstance(chained, BaseException):
                pending.append(chained)
    return None


def _is_credential_label_conflict(exc: IntegrityError) -> bool:
    if _integrity_constraint_name(exc) == _CREDENTIAL_LABEL_CONSTRAINT:
        return True
    return (
        "UNIQUE constraint failed: llm_credentials.provider_id, llm_credentials.label"
    ) in str(exc.orig)
