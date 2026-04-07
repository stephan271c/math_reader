from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.services.ocr_runtime import OcrRuntimeManager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    runtime_manager: OcrRuntimeManager | None = getattr(app.state, "ocr_runtime_manager", None)
    if runtime_manager is not None and runtime_manager.settings.ocr_enabled:
        await runtime_manager.ensure_runtime_async()
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title=settings.app_name, lifespan=_lifespan)
    app.state.settings = settings
    app.state.ocr_runtime_manager = OcrRuntimeManager(settings)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
