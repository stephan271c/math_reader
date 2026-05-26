from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import app.db.models  # noqa: F401
from app.api.router import api_router
from app.chat.agent.runtime import (
    close_pdf_chat_agent,
    start_pdf_chat_agent,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.ingestion.runtime import OcrRuntimeManager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    await start_pdf_chat_agent(app)
    try:
        runtime_manager: OcrRuntimeManager | None = getattr(
            app.state,
            "ocr_runtime_manager",
            None,
        )
        if runtime_manager is not None and runtime_manager.settings.ocr_enabled:
            await runtime_manager.ensure_runtime_async(verify_generation=False)
        yield
    finally:
        await close_pdf_chat_agent(app)


async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title=settings.app_name, lifespan=_lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = settings
    app.state.ocr_runtime_manager = OcrRuntimeManager(settings)
    app.add_exception_handler(AppError, app_error_handler)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
