from fastapi import APIRouter

from app.api.routes.documents import router as documents_router
from app.api.routes.projects import router as projects_router
from app.api.routes.threads import router as threads_router

api_router = APIRouter()
api_router.include_router(projects_router, tags=["projects"])
api_router.include_router(documents_router, tags=["documents"])
api_router.include_router(threads_router, tags=["threads"])

