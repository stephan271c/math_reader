"""Secret-redacted LLM registry HTTP API."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.llm_registry.schemas import (
    CatalogRead,
    ConnectionStatusRead,
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelRead,
    ProviderRead,
    TaskAuthorityUpdate,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


router = APIRouter(prefix="/llm")
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get(
    "/providers", response_model=list[ProviderRead], operation_id="listLlmProviders"
)
async def list_providers(session: Session) -> list[ProviderRead]:
    return [
        ProviderRead(
            id=row.id,
            display_name=row.display_name,
            default_base_url=row.default_base_url,
            supports_manual_models=row.discovery_capability == "manual",
        )
        for row in await LlmRegistryService(session).list_providers()
    ]


@router.get(
    "/providers/{provider_id}/connection",
    response_model=ConnectionStatusRead | None,
    operation_id="getLlmProviderConnection",
)
async def get_connection(
    provider_id: UUID, session: Session
) -> ConnectionStatusRead | None:
    return await LlmRegistryService(session).get_connection_status(provider_id)


@router.put(
    "/providers/{provider_id}/connection",
    response_model=ConnectionStatusRead,
    operation_id="putLlmProviderConnection",
)
async def put_connection(
    provider_id: UUID,
    payload: ConnectionUpsert,
    request: Request,
    session: Session,
) -> ConnectionStatusRead:
    connection = await LlmRegistryService(session).put_connection(provider_id, payload)
    request.app.state.llm_catalog_refresher.request_refresh(provider_id)
    return connection


@router.patch(
    "/providers/{provider_id}/connection",
    response_model=ConnectionStatusRead,
    operation_id="updateLlmProviderConnection",
)
async def update_connection(
    provider_id: UUID,
    payload: ConnectionUpdate,
    request: Request,
    session: Session,
) -> ConnectionStatusRead:
    connection = await LlmRegistryService(session).update_connection(
        provider_id, payload
    )
    if "base_url_override" in payload.model_fields_set:
        request.app.state.llm_catalog_refresher.request_refresh(provider_id)
    return connection


@router.delete(
    "/providers/{provider_id}/connection",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteLlmProviderConnection",
)
async def delete_connection(provider_id: UUID, session: Session) -> Response:
    await LlmRegistryService(session).delete_connection(provider_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/providers/{provider_id}/models",
    response_model=CatalogRead,
    operation_id="listLlmModels",
)
async def list_models(provider_id: UUID, session: Session) -> CatalogRead:
    return await LlmRegistryService(session).list_models(provider_id)


@router.post(
    "/providers/{provider_id}/models",
    response_model=ModelRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createManualLlmModel",
)
async def create_manual_model(
    provider_id: UUID,
    payload: ManualModelCreate,
    session: Session,
) -> ModelRead:
    return await LlmRegistryService(session).create_manual_model(provider_id, payload)


@router.patch(
    "/providers/{provider_id}/models/{model_id}",
    response_model=ModelRead,
    operation_id="updateManualLlmModel",
)
async def update_manual_model(
    provider_id: UUID,
    model_id: UUID,
    payload: ManualModelUpdate,
    session: Session,
) -> ModelRead:
    return await LlmRegistryService(session).update_manual_model(
        provider_id, model_id, payload
    )


@router.post(
    "/providers/{provider_id}/models/refresh",
    response_model=CatalogRead,
    operation_id="refreshLlmModels",
)
async def refresh_models(provider_id: UUID, session: Session) -> CatalogRead:
    return await LlmRegistryService(session).refresh_models(provider_id)


@router.post(
    "/providers/{provider_id}/models/try-discovery",
    response_model=CatalogRead,
    operation_id="tryDiscoverLlmModels",
)
async def try_models(provider_id: UUID, session: Session) -> CatalogRead:
    return await LlmRegistryService(session).try_models(provider_id)


@router.get(
    "/task-selections",
    response_model=list[TaskSelectionRead],
    operation_id="listLlmTaskSelections",
)
async def list_task_selections(
    request: Request, session: Session
) -> list[TaskSelectionRead]:
    return await LlmRegistryService(session).list_task_selections(
        settings=request.app.state.settings
    )


@router.put(
    "/task-selections/{task_kind}",
    response_model=TaskSelectionRead,
    operation_id="updateLlmTaskSelection",
)
async def update_task_selection(
    task_kind: LlmTaskKind,
    payload: TaskSelectionUpdate,
    request: Request,
    session: Session,
) -> TaskSelectionRead:
    return await LlmRegistryService(session).update_task_selection(
        task_kind, payload, settings=request.app.state.settings
    )


@router.put(
    "/task-authorities/{task_kind}",
    response_model=TaskSelectionRead,
    operation_id="updateLlmTaskAuthority",
)
async def update_task_authority(
    task_kind: LlmTaskKind,
    payload: TaskAuthorityUpdate,
    request: Request,
    session: Session,
) -> TaskSelectionRead:
    return await LlmRegistryService(session).update_task_authority(
        task_kind,
        mode=payload.mode,
        settings=request.app.state.settings,
    )
