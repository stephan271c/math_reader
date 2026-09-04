"""Secret-redacted current-state LLM registry HTTP API."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.llm_registry.schemas import (
    CatalogRead,
    ConnectionStatusRead,
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
    ModelContextRead,
    ModelContextUpdate,
    ModelRead,
    ProviderSummaryRead,
    RouteOptionsRead,
    TaskSelectionRead,
    TaskSelectionUpdate,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind


router = APIRouter(prefix="/llm")
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get(
    "/providers",
    response_model=list[ProviderSummaryRead],
    operation_id="listLlmProviders",
)
async def list_providers(session: Session) -> list[ProviderSummaryRead]:
    return await LlmRegistryService(session).list_provider_summaries()


@router.get(
    "/providers/{provider_slug}/connection",
    response_model=ConnectionStatusRead | None,
    operation_id="getLlmProviderConnection",
)
async def get_connection(
    provider_slug: str, session: Session
) -> ConnectionStatusRead | None:
    return await LlmRegistryService(session).get_connection_status(provider_slug)


@router.put(
    "/providers/{provider_slug}/connection",
    response_model=ConnectionStatusRead,
    operation_id="putLlmProviderConnection",
)
async def put_connection(
    provider_slug: str, payload: ConnectionUpsert, session: Session
) -> ConnectionStatusRead:
    return await LlmRegistryService(session).put_connection(provider_slug, payload)


@router.patch(
    "/providers/{provider_slug}/connection",
    response_model=ConnectionStatusRead,
    operation_id="updateLlmProviderConnection",
)
async def update_connection(
    provider_slug: str, payload: ConnectionUpdate, session: Session
) -> ConnectionStatusRead:
    return await LlmRegistryService(session).update_connection(provider_slug, payload)


@router.delete(
    "/providers/{provider_slug}/connection",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteLlmProviderConnection",
)
async def delete_connection(provider_slug: str, session: Session) -> Response:
    await LlmRegistryService(session).delete_connection(provider_slug)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/providers/{provider_slug}/models",
    response_model=CatalogRead,
    operation_id="listLlmModels",
)
async def list_models(
    provider_slug: str,
    session: Session,
    q: Annotated[str | None, Query(max_length=200)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> CatalogRead:
    return await LlmRegistryService(session).list_models(
        provider_slug, query=q, offset=offset, limit=limit
    )


@router.put(
    "/providers/{provider_slug}/models/{remote_model_id:path}/enable",
    response_model=ModelRead,
    operation_id="enableLlmModel",
)
async def enable_model(
    provider_slug: str, remote_model_id: str, session: Session
) -> ModelRead:
    return await LlmRegistryService(session).enable_model(
        provider_slug, remote_model_id
    )


@router.delete(
    "/providers/{provider_slug}/models/{remote_model_id:path}/enable",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="disableLlmModel",
)
async def disable_model(
    provider_slug: str, remote_model_id: str, session: Session
) -> Response:
    await LlmRegistryService(session).disable_model(provider_slug, remote_model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/route-options",
    response_model=RouteOptionsRead,
    operation_id="listLlmRouteOptions",
)
async def list_route_options(session: Session) -> RouteOptionsRead:
    return await LlmRegistryService(session).list_route_options()


@router.get(
    "/providers/{provider_slug}/model-context/{remote_model_id:path}",
    response_model=ModelContextRead,
    operation_id="getLlmModelContext",
)
async def get_model_context(
    provider_slug: str, remote_model_id: str, session: Session
) -> ModelContextRead:
    return await LlmRegistryService(session).get_model_context(
        provider_slug, remote_model_id
    )


@router.patch(
    "/providers/{provider_slug}/model-context/{remote_model_id:path}",
    response_model=ModelContextRead,
    operation_id="updateLlmModelContext",
)
async def update_model_context(
    provider_slug: str,
    remote_model_id: str,
    payload: ModelContextUpdate,
    session: Session,
) -> ModelContextRead:
    return await LlmRegistryService(session).update_model_context(
        provider_slug, remote_model_id, payload
    )


@router.post(
    "/providers/{provider_slug}/models",
    response_model=ModelRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createManualLlmModel",
)
async def create_manual_model(
    provider_slug: str, payload: ManualModelCreate, session: Session
) -> ModelRead:
    return await LlmRegistryService(session).create_manual_model(provider_slug, payload)


@router.patch(
    "/providers/{provider_slug}/models/{remote_model_id:path}",
    response_model=ModelRead,
    operation_id="updateManualLlmModel",
)
async def update_manual_model(
    provider_slug: str,
    remote_model_id: str,
    payload: ManualModelUpdate,
    session: Session,
) -> ModelRead:
    return await LlmRegistryService(session).update_manual_model(
        provider_slug, remote_model_id, payload
    )


@router.delete(
    "/providers/{provider_slug}/models/{remote_model_id:path}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteManualLlmModel",
)
async def delete_manual_model(
    provider_slug: str, remote_model_id: str, session: Session
) -> Response:
    await LlmRegistryService(session).delete_manual_model(
        provider_slug, remote_model_id
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/providers/{provider_slug}/models/refresh",
    response_model=CatalogRead,
    operation_id="refreshLlmModels",
)
async def refresh_models(provider_slug: str, session: Session) -> CatalogRead:
    return await LlmRegistryService(session).refresh_models(provider_slug)


@router.get(
    "/task-selections",
    response_model=list[TaskSelectionRead],
    operation_id="listLlmTaskSelections",
)
async def list_task_selections(
    request: Request, session: Session
) -> list[TaskSelectionRead]:
    return await LlmTaskRouter(session).list_task_selections(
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
    return await LlmTaskRouter(session).update_task_selection(
        task_kind, payload, settings=request.app.state.settings
    )


@router.delete(
    "/task-selections/{task_kind}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteLlmTaskSelection",
)
async def delete_task_selection(
    task_kind: LlmTaskKind,
    session: Session,
) -> Response:
    await LlmTaskRouter(session).delete_task_selection(task_kind)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
