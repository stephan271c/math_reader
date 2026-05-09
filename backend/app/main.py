from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import app.db.models  # noqa: F401
from app.api.router import api_router
from app.chat.graph.checkpointer import generate_checkpointer
from app.chat.graph.pdf_chat import create_pdf_chat_agent
from app.core.config import Settings, get_settings
from app.ingestion.runtime import OcrRuntimeManager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(generate_checkpointer())
        app.state.pdf_chat_graph = create_pdf_chat_agent(checkpointer=checkpointer)
        runtime_manager: OcrRuntimeManager | None = getattr(app.state, "ocr_runtime_manager", None)
        if runtime_manager is not None and runtime_manager.settings.ocr_enabled:
            await runtime_manager.ensure_runtime_async(verify_generation=False)
        yield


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
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
