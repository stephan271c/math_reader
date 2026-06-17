from __future__ import annotations

from fastapi import APIRouter

from app.documents.routes.chat_anchors import router as chat_anchor_router
from app.documents.routes.core import router as core_router
from app.documents.routes.pdf import router as pdf_router
from app.documents.routes.selection import router as selection_router
from app.documents.routes.statements import router as statement_router

router = APIRouter()
router.include_router(core_router)
router.include_router(statement_router)
router.include_router(pdf_router)
router.include_router(selection_router)
router.include_router(chat_anchor_router)
