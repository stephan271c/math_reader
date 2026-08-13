"""Secret-redacted LLM registry HTTP API."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.llm_registry.schemas import (
    CatalogRead,
    CredentialCreate,
    CredentialStatusRead,
    CredentialUpdate,
    ProviderRead,
)
from app.llm_registry.service import LlmRegistryService


router = APIRouter(prefix="/llm")
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get(
    "/providers", response_model=list[ProviderRead], operation_id="listLlmProviders"
)
async def list_providers(session: Session) -> list[ProviderRead]:
    return [
        ProviderRead.model_validate(row)
        for row in await LlmRegistryService(session).list_providers()
    ]


@router.get(
    "/providers/{provider_id}/credentials",
    response_model=list[CredentialStatusRead],
    operation_id="listLlmCredentials",
)
async def list_credentials(
    provider_id: UUID, session: Session
) -> list[CredentialStatusRead]:
    return await LlmRegistryService(session).list_credentials(provider_id)


@router.post(
    "/providers/{provider_id}/credentials",
    response_model=CredentialStatusRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createLlmCredential",
)
async def create_credential(
    provider_id: UUID, payload: CredentialCreate, session: Session
) -> CredentialStatusRead:
    return await LlmRegistryService(session).create_credential(provider_id, payload)


@router.get(
    "/providers/{provider_id}/credentials/{credential_id}",
    response_model=CredentialStatusRead,
    operation_id="getLlmCredentialStatus",
)
async def get_credential(
    provider_id: UUID, credential_id: UUID, session: Session
) -> CredentialStatusRead:
    return CredentialStatusRead.model_validate(
        await LlmRegistryService(session).get_credential(provider_id, credential_id)
    )


@router.patch(
    "/providers/{provider_id}/credentials/{credential_id}",
    response_model=CredentialStatusRead,
    operation_id="updateLlmCredential",
)
async def update_credential(
    provider_id: UUID, credential_id: UUID, payload: CredentialUpdate, session: Session
) -> CredentialStatusRead:
    return await LlmRegistryService(session).update_credential(
        provider_id, credential_id, payload
    )


@router.delete(
    "/providers/{provider_id}/credentials/{credential_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteLlmCredential",
)
async def delete_credential(
    provider_id: UUID, credential_id: UUID, session: Session
) -> Response:
    await LlmRegistryService(session).delete_credential(provider_id, credential_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/providers/{provider_id}/credentials/{credential_id}/models",
    response_model=CatalogRead,
    operation_id="listLlmModels",
)
async def list_models(
    provider_id: UUID, credential_id: UUID, session: Session
) -> CatalogRead:
    return await LlmRegistryService(session).list_models(provider_id, credential_id)


@router.post(
    "/providers/{provider_id}/credentials/{credential_id}/models/refresh",
    response_model=CatalogRead,
    operation_id="refreshLlmModels",
)
async def refresh_models(
    provider_id: UUID, credential_id: UUID, session: Session
) -> CatalogRead:
    return await LlmRegistryService(session).refresh_models(provider_id, credential_id)
