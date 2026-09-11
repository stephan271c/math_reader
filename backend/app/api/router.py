"""Top-level API router and shared documented error response contract."""

from http import HTTPStatus

from fastapi import APIRouter

from app.chat.routes import router as chat_router
from app.core.error_responses import error_response_metadata
from app.documents.routes import router as documents_router
from app.llm_registry.routes import router as llm_registry_router
from app.projects.routes import router as projects_router
from app.projects.artifact_routes import router as project_artifacts_router
from app.settings.routes import router as settings_router

api_router = APIRouter(
    # Runtime exception handlers emit this envelope; the router advertises it
    # once for the statuses that route modules commonly raise.
    responses=error_response_metadata(
        int(HTTPStatus.BAD_REQUEST),
        int(HTTPStatus.NOT_FOUND),
        int(HTTPStatus.CONFLICT),
        int(HTTPStatus.UNSUPPORTED_MEDIA_TYPE),
        int(HTTPStatus.UNPROCESSABLE_ENTITY),
        int(HTTPStatus.INTERNAL_SERVER_ERROR),
        int(HTTPStatus.SERVICE_UNAVAILABLE),
    )
)
api_router.include_router(projects_router, tags=["projects"])
api_router.include_router(project_artifacts_router, tags=["projects"])
api_router.include_router(documents_router, tags=["documents"])
api_router.include_router(chat_router, tags=["chat"])
api_router.include_router(llm_registry_router, tags=["llm-registry"])
api_router.include_router(settings_router, tags=["settings"])
