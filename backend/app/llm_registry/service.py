"""Application service for registry CRUD and transactional model discovery."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import httpx
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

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
)
from app.llm_registry.schemas import (
    CatalogRead,
    CredentialCreate,
    CredentialStatusRead,
    CredentialUpdate,
    ModelRead,
)


SEEDED_PROVIDERS = (
    (
        UUID("64e45779-c1f7-5c6a-a2c0-124576870001"),
        "zai",
        "Z.ai",
        "zai",
        "https://api.z.ai/api/paas/v4",
        "remote",
    ),
    (
        UUID("64e45779-c1f7-5c6a-a2c0-124576870002"),
        "openai",
        "OpenAI",
        "openai",
        "https://api.openai.com/v1",
        "remote",
    ),
    (
        UUID("64e45779-c1f7-5c6a-a2c0-124576870003"),
        "openai-compatible",
        "OpenAI-compatible",
        "openai_compatible",
        None,
        "manual",
    ),
    (
        UUID("64e45779-c1f7-5c6a-a2c0-124576870004"),
        "openrouter",
        "OpenRouter",
        "openrouter",
        "https://openrouter.ai/api/v1",
        "remote",
    ),
    (
        UUID("64e45779-c1f7-5c6a-a2c0-124576870005"),
        "anthropic",
        "Anthropic",
        "anthropic",
        "https://api.anthropic.com/v1",
        "remote",
    ),
)


class LlmRegistryService:
    def __init__(
        self, session: AsyncSession, *, client: httpx.AsyncClient | None = None
    ) -> None:
        self.session = session
        self.client = client

    async def list_providers(self) -> list[LlmProvider]:
        await self._ensure_seeded()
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
                .where(LlmCredential.provider_id == provider_id)
                .order_by(LlmCredential.label, LlmCredential.id)
            )
        ).all()
        return [CredentialStatusRead.model_validate(row) for row in rows]

    async def create_credential(
        self, provider_id: UUID, payload: CredentialCreate
    ) -> CredentialStatusRead:
        await self._provider(provider_id)
        secret = {
            key: value.get_secret_value() for key, value in payload.secret_json.items()
        }
        if any(not value.strip() for value in secret.values()):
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
        except Exception as exc:
            await self.session.rollback()
            raise ConflictError("A credential with this label already exists.") from exc
        return CredentialStatusRead.model_validate(record)

    async def get_credential(
        self, provider_id: UUID, credential_id: UUID, *, with_secret: bool = False
    ) -> LlmCredential:
        query = select(LlmCredential).where(
            LlmCredential.provider_id == provider_id, LlmCredential.id == credential_id
        )
        if with_secret:
            from sqlalchemy.orm import undefer

            query = query.options(undefer(LlmCredential.secret_json))
        record = await self.session.scalar(query)
        if record is None:
            raise NotFoundError("LLM credential was not found.")
        return record

    async def update_credential(
        self, provider_id: UUID, credential_id: UUID, payload: CredentialUpdate
    ) -> CredentialStatusRead:
        record = await self.get_credential(provider_id, credential_id)
        if payload.label is not None:
            record.label = payload.label.strip()
        if payload.enabled is not None:
            record.enabled = payload.enabled
        await self.session.commit()
        return CredentialStatusRead.model_validate(record)

    async def delete_credential(self, provider_id: UUID, credential_id: UUID) -> None:
        record = await self.get_credential(provider_id, credential_id)
        await self.session.delete(record)
        await self.session.commit()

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

    async def refresh_models(
        self, provider_id: UUID, credential_id: UUID
    ) -> CatalogRead:
        provider = await self._provider(provider_id)
        credential = await self.get_credential(
            provider_id, credential_id, with_secret=True
        )
        if not provider.enabled or not credential.enabled:
            raise ConflictError(
                "Disabled providers or credentials cannot be refreshed."
            )
        if provider.discovery_capability != "remote":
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
            raise UnprocessableEntityError(str(exc)) from None
        except (httpx.HTTPError, ValueError) as exc:
            raise ServiceUnavailableError(
                "Model discovery failed; the cached catalog was retained."
            ) from exc
        finally:
            if owned_client:
                await client.aclose()
        await self._replace_catalog(provider_id, credential_id, discovered)
        return await self.list_models(provider_id, credential_id)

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
                availability.last_seen_at = now
        await self.session.commit()

    async def _provider(self, provider_id: UUID) -> LlmProvider:
        await self._ensure_seeded()
        provider = await self.session.get(LlmProvider, provider_id)
        if provider is None:
            raise NotFoundError("LLM provider was not found.")
        return provider

    async def _ensure_seeded(self) -> None:
        if await self.session.scalar(select(LlmProvider.id).limit(1)) is not None:
            return
        self.session.add_all(
            [
                LlmProvider(
                    id=id_,
                    slug=slug,
                    display_name=name,
                    adapter_family=family,
                    default_base_url=url,
                    discovery_capability=capability,
                    enabled=True,
                )
                for id_, slug, name, family, url, capability in SEEDED_PROVIDERS
            ]
        )
        await self.session.commit()
