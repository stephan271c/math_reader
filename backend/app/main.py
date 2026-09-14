"""FastAPI application factory and process startup wiring.

This module owns app construction, middleware/router registration, and
lifespan resources that should exist once per web process.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
import logging
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import mapped models so SQLAlchemy metadata is populated before services and
# routers use the application session factory.
import app.db.models  # noqa: F401
from app.api.router import api_router
from app.arxiv.admission import ArxivRequestGate
from app.arxiv.client import ArxivClient, build_httpx_client
from app.arxiv.maintenance import run_daily_arxiv_read_snapshot_prune
from app.chat.agent.runtime import (
    close_pdf_chat_agent,
    start_pdf_chat_agent,
)
from app.chat.agent.checkpoint_retention import run_daily_langgraph_checkpoint_cleanup
from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.retained import RetainedChatRunManager
from app.chat.initial_title import InitialChatTitleService
from app.core.config import Settings, get_settings
from app.core.daily_run import DailyRunGate
from app.core.exception_handlers import register_exception_handlers
from app.core.request_id import request_id_middleware
from app.db.session import get_session_factory
from app.db.types import validate_production_embedding_dimensions
from app.external_sources.scheduler import ExternalSourceScheduler
from app.ingestion.maintenance import (
    run_daily_processing_checkpoint_prune,
)
from app.llm_registry.context_metadata import reconcile_missing_model_context_limits
from app.observability.logging import configure_logging
from app.observability.middleware import request_timing_middleware
from app.observability.diagnostics import DiagnosticRecorder
from app.rag.embeddings import EmbeddingModelCache
from app.settings.application_preferences import (
    get_process_boot_ocr_preference,
    get_process_boot_vector_embedding_preference,
    ApplicationPreferencesRepository,
    OcrSettingsService,
    resolve_process_application_preferences_path,
    VectorEmbeddingSettingsService,
)

logger = logging.getLogger(__name__)


async def _run_startup_maintenance(app: FastAPI, *, run_at: datetime) -> None:
    """Group best-effort cleanup jobs behind one cancellable lifespan task."""

    session_factory = app.state.session_factory
    await _run_startup_maintenance_step(
        "LLM context metadata refresh",
        reconcile_missing_model_context_limits(session_factory),
    )
    await _run_startup_maintenance_step(
        "processing checkpoint cleanup",
        run_daily_processing_checkpoint_prune(
            session_factory,
            gate=app.state.processing_checkpoint_prune_gate,
            run_at=run_at,
        ),
    )
    settings = app.state.settings
    checkpoint_history = app.state.pdf_chat_checkpoint_history
    if checkpoint_history is not None:
        await _run_startup_maintenance_step(
            "LangGraph orphan checkpoint cleanup",
            run_daily_langgraph_checkpoint_cleanup(
                session_factory,
                checkpointer=checkpoint_history.checkpointer,
                mutation_authority=app.state.chat_mutation_authority,
                gate=app.state.langgraph_checkpoint_cleanup_gate,
                run_at=run_at,
                batch_size=settings.langgraph_checkpoint_cleanup_batch_size,
            ),
        )
    await _run_startup_maintenance_step(
        "arXiv read snapshot cleanup",
        run_daily_arxiv_read_snapshot_prune(
            session_factory,
            gate=app.state.arxiv_read_snapshot_prune_gate,
            run_at=run_at,
            retention=timedelta(days=settings.arxiv_read_snapshot_retention_days),
            batch_size=settings.arxiv_read_snapshot_cleanup_batch_size,
        ),
    )
    logger.info("Startup maintenance completed.")


async def _run_startup_maintenance_step(
    name: str,
    awaitable: Awaitable[Any],
) -> None:
    """Log cleanup failures without aborting app startup."""

    try:
        await awaitable
    except Exception:
        logger.warning("Startup maintenance step failed: %s.", name)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Start process-scoped services and tear them down with the ASGI lifespan."""

    application_preferences_repository = ApplicationPreferencesRepository(
        resolve_process_application_preferences_path()
    )
    active_ocr_preference = get_process_boot_ocr_preference()
    app.state.ocr_settings_service = OcrSettingsService(
        application_preferences_repository,
        active=active_ocr_preference,
    )
    app.state.vector_embedding_settings_service = VectorEmbeddingSettingsService(
        application_preferences_repository,
        active=get_process_boot_vector_embedding_preference(),
    )
    # One client can serve imports and research: the process gate owns legacy
    # metadata API concurrency, while the normal pool leaves PDF/source/HTML
    # work independent of that admission policy.
    arxiv_http_client = build_httpx_client(app.state.settings)
    arxiv_request_gate = ArxivRequestGate()
    app.state.arxiv_http_client = arxiv_http_client
    app.state.arxiv_request_gate = arxiv_request_gate
    app.state.arxiv_client = ArxivClient(
        arxiv_http_client,
        app.state.settings,
        metadata_request_gate=arxiv_request_gate,
    )
    startup_maintenance_task: asyncio.Task[None] | None = None
    external_source_scheduler = ExternalSourceScheduler(
        app.state.session_factory,
        settings=app.state.settings,
    )
    app.state.external_source_scheduler = external_source_scheduler
    try:
        await start_pdf_chat_agent(app)
        # Retention cleanup is best effort and starts only after the chat saver
        # has established its framework-owned tables. Serving does not wait on it.
        startup_maintenance_task = asyncio.create_task(
            _run_startup_maintenance(app, run_at=datetime.now(UTC))
        )
        await external_source_scheduler.start()
        yield
    finally:
        try:
            await external_source_scheduler.stop()
            if (
                startup_maintenance_task is not None
                and not startup_maintenance_task.done()
            ):
                startup_maintenance_task.cancel()
            if startup_maintenance_task is not None:
                with suppress(asyncio.CancelledError):
                    await startup_maintenance_task
            await app.state.retained_chat_run_manager.shutdown()
            await app.state.chat_mutation_authority.shutdown()
            await close_pdf_chat_agent(app)
        finally:
            await arxiv_http_client.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app with configured state, middleware, handlers, and routes."""

    settings = settings or get_settings()
    validate_production_embedding_dimensions(settings.pgvector_dimensions)
    configure_logging(settings)
    app = FastAPI(title=settings.app_name, lifespan=_lifespan)
    session_factory = get_session_factory()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["x-resumable-stream-id", "ETag"],
    )

    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.embedding_runtime = EmbeddingModelCache(settings)
    app.state.processing_checkpoint_prune_gate = DailyRunGate()
    app.state.langgraph_checkpoint_cleanup_gate = DailyRunGate()
    app.state.arxiv_read_snapshot_prune_gate = DailyRunGate()
    # Chat mutation correctness deliberately assumes one trusted local user and
    # exactly one chat-serving API process. Celery workers do not mutate
    # ChatThread.metadata_json. Supporting shared users or multiple chat writers
    # requires a new approved authorization/fencing design.
    app.state.chat_mutation_authority = ChatMutationAuthority(session_factory)
    app.state.retained_chat_run_manager = RetainedChatRunManager(
        app.state.chat_mutation_authority,
        initial_title_generator=InitialChatTitleService(
            session_factory,
            app.state.chat_mutation_authority,
            settings=settings,
        ),
    )
    app.state.diagnostic_recorder = DiagnosticRecorder()
    app.middleware("http")(request_timing_middleware)
    # Registered after timing so request logs and handlers observe the same
    # request ID that will be echoed in the response header.
    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    # Liveness probe for Compose healthchecks and the dev/prod launchers.
    # Mounted at the root (not under /api/v1) because it is infrastructure, not
    # API surface. Intentionally shallow: it confirms the ASGI process is
    # accepting requests, not that dependencies (db/redis) are reachable —
    # those are gated by Compose depends_on healthchecks on the callers.
    @app.get("/health", operation_id="health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
