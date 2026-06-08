from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import app.db.models  # noqa: F401
from app.api.router import api_router
from app.chat.agent.runtime import (
    close_pdf_chat_agent,
    start_pdf_chat_agent,
)
from app.core.config import Settings, get_settings
from app.core.exception_handlers import register_exception_handlers
from app.core.request_id import request_id_middleware
from app.db.session import get_session_factory
from app.ingestion.maintenance import (
    best_effort_prune_extraction_pipeline_configs_once_per_day,
)
from app.ingestion.runtime import OcrRuntimeManager
from app.observability.logging import configure_logging
from app.observability.maintenance import (
    best_effort_prune_observability_logs_once_per_day,
)
from app.observability.middleware import request_timing_middleware
from app.observability.service import ObservabilityService


@asynccontextmanager
async def _lifespan(app: FastAPI):
    await best_effort_prune_observability_logs_once_per_day(
        get_session_factory(),
        app.state.settings,
    )
    await best_effort_prune_extraction_pipeline_configs_once_per_day(
        get_session_factory()
    )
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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)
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
    app.state.observability_service = ObservabilityService(
        get_session_factory(),
        settings,
    )
    app.middleware("http")(request_timing_middleware)
    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
