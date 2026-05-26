from __future__ import annotations

from fastapi import APIRouter

from app.documents.chat_anchor_routes import router as chat_anchor_router
from app.documents.core_routes import router as core_router
from app.documents.pdf_routes import router as pdf_router
from app.documents.selection_routes import router as selection_router
from app.documents.statement_routes import router as statement_router

router = APIRouter()
router.include_router(core_router)
router.include_router(statement_router)
router.include_router(pdf_router)
router.include_router(selection_router)
router.include_router(chat_anchor_router)
