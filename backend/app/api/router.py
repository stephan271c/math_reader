from fastapi import APIRouter

from app.chat.routes import router as chat_router
from app.documents.routes import router as documents_router
from app.projects.routes import router as projects_router

api_router = APIRouter()
api_router.include_router(projects_router, tags=["projects"])
api_router.include_router(documents_router, tags=["documents"])
api_router.include_router(chat_router, tags=["chat"])
