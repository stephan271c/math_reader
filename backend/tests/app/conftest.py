from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from tests.app.observability.recording import install_telemetry_capture

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from fastapi import FastAPI
    from httpx import AsyncClient
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from tests.app.factories import AppTestFactory
    from tests.app.task_captures import CapturedDocumentTasks


@pytest.fixture(scope="session")
def openapi_schema() -> dict:
    """Generate the public manifest once for all domain OpenAPI contracts."""
    from app.core.config import Settings
    from app.main import create_app

    app = create_app(
        Settings(
            _env_file=None,
            ocr_enabled=False,
            ocr_manage_container=False,
        )
    )
    return app.openapi()


@pytest.fixture(autouse=True)
def isolate_user_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Keep every app test away from the developer's real user configuration."""

    from app.settings.application_preferences import (
        get_process_boot_ocr_preference,
        get_process_boot_vector_embedding_preference,
    )

    monkeypatch.setenv(
        "MATH_READER_CONFIG_PATH",
        str(tmp_path / "user-config" / "config.json"),
    )
    monkeypatch.setenv(
        "MATH_READER_OCR_BOOT_PREFERENCE",
        '{"provider":"glmocr"}',
    )
    monkeypatch.setenv(
        "MATH_READER_VECTOR_EMBEDDING_BOOT_PREFERENCE",
        '{"device":"gpu"}',
    )
    get_process_boot_ocr_preference.cache_clear()
    get_process_boot_vector_embedding_preference.cache_clear()
    try:
        yield
    finally:
        get_process_boot_ocr_preference.cache_clear()
        get_process_boot_vector_embedding_preference.cache_clear()


@pytest_asyncio.fixture
async def session_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    from sqlalchemy import event
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool
    from uuid import UUID

    import app.db.models  # noqa: F401
    from app.core.config import get_settings
    from app.db.base import Base
    from app.db.session import get_engine, get_session_factory
    from app.llm_registry.models import LlmProvider, LlmTaskAuthority
    from tests.app.db.migration_test_support import load_migration_module

    database_path = tmp_path / "test.sqlite3"
    database_url = f"sqlite+aiosqlite:///{database_path}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")

    def create_test_engine(*args, **kwargs):
        kwargs.setdefault("poolclass", NullPool)
        return create_async_engine(*args, **kwargs)

    monkeypatch.setattr("app.db.session.create_async_engine", create_test_engine)
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    engine = get_engine()
    if database_url.startswith("sqlite"):
        event.listen(engine.sync_engine, "connect", _enable_sqlite_foreign_keys)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        provider_manifest = load_migration_module("0069_add_llm_registry.py")
        await connection.execute(
            LlmProvider.__table__.insert(),
            [
                {
                    "id": UUID(id_),
                    "slug": slug,
                    "display_name": display_name,
                    "adapter_family": adapter_family,
                    "default_base_url": default_base_url,
                    "discovery_capability": discovery_capability,
                    "enabled": True,
                }
                for (
                    id_,
                    slug,
                    display_name,
                    adapter_family,
                    default_base_url,
                    discovery_capability,
                ) in provider_manifest.PROVIDERS
            ],
        )
        # Direct service tests provide a complete emergency chat route after
        # schema creation. Persist the corresponding named authority explicitly,
        # just as production migration 0089 does for configured environments.
        await connection.execute(
            LlmTaskAuthority.__table__.insert().values(
                task_kind="agent_chat",
                mode="environment",
            )
        )

    factory = get_session_factory()
    try:
        yield factory
    finally:
        await engine.dispose()
        get_settings.cache_clear()
        get_engine.cache_clear()
        get_session_factory.cache_clear()


@pytest.fixture
def captured_document_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> CapturedDocumentTasks:
    import threading
    from uuid import UUID

    from tests.app.task_captures import CapturedDocumentTasks

    captures = CapturedDocumentTasks()

    async def enqueue_ocr(
        self,
        document_id,
        extraction_config_reference=None,
        *,
        expected_generation_id,
        parent_request_id,
    ):
        from app.document_pipeline.publication import EnqueuedPipelineTask

        captures.record_ocr(
            document_id,
            extraction_config_reference,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
            thread_id=threading.get_ident(),
        )
        return EnqueuedPipelineTask(
            pipeline_phase="ocr",
            document_id=UUID(str(document_id)),
            celery_task_id=f"ocr-{len(captures.ocr_calls)}",
            parent_request_id=parent_request_id,
        )

    async def enqueue_statements(
        self,
        document_id,
        extraction_config_reference=None,
        *,
        expected_generation_id,
        parent_request_id,
    ):
        from app.document_pipeline.publication import EnqueuedPipelineTask

        captures.record_statements(
            document_id,
            extraction_config_reference,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
            thread_id=threading.get_ident(),
        )
        return EnqueuedPipelineTask(
            pipeline_phase="statement_extraction",
            document_id=UUID(str(document_id)),
            celery_task_id=f"statements-{len(captures.statement_calls)}",
            parent_request_id=parent_request_id,
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.CeleryDocumentPipelinePublisher.dispatch_ocr",
        enqueue_ocr,
    )
    monkeypatch.setattr(
        "app.document_pipeline.dispatch.CeleryDocumentPipelinePublisher.dispatch_statements",
        enqueue_statements,
    )

    async def enqueue_rag(
        self,
        document_id,
        *,
        parent_request_id,
        run_token,
        expected_generation_id,
    ):
        from app.document_pipeline.publication import EnqueuedPipelineTask

        captures.record_rag(
            document_id,
            expected_generation_id=expected_generation_id,
            run_token=run_token,
            parent_request_id=parent_request_id,
            thread_id=threading.get_ident(),
        )
        return EnqueuedPipelineTask(
            pipeline_phase="rag",
            document_id=UUID(str(document_id)),
            celery_task_id=f"rag-{len(captures.rag_calls)}",
            parent_request_id=parent_request_id,
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.CeleryDocumentPipelinePublisher.dispatch_rag",
        enqueue_rag,
    )
    return captures


@pytest_asyncio.fixture
async def app(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    captured_document_tasks: CapturedDocumentTasks,
) -> AsyncIterator[FastAPI]:
    from app.api.dependencies import get_session
    from app.core.config import get_settings
    from app.main import create_app
    from tests.app.chat_agent_helpers import EchoChatModel, create_test_pdf_chat_agent

    monkeypatch.setenv("OCR_ENABLED", "false")
    monkeypatch.setenv("OCR_MANAGE_CONTAINER", "false")
    # The shared app fixture installs an in-process test model. Keep admission's
    # backend-owned route contract configured without storing or transmitting a
    # browser credential; the test agent factory below never calls this endpoint.
    monkeypatch.setenv("LLM_MODEL", "test-chat-model")
    monkeypatch.setenv("LLM_API_KEY", "test-chat-key")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.test/v1")
    get_settings.cache_clear()
    test_session_factory = session_factory

    def create_app_test_pdf_chat_agent(
        *,
        checkpointer,
        session_factory: async_sessionmaker[AsyncSession],
        settings,
        embedding_runtime,
        arxiv_research_service,
    ):
        del session_factory, settings, embedding_runtime, arxiv_research_service
        return create_test_pdf_chat_agent(
            model=EchoChatModel(),
            checkpointer=checkpointer,
            session_factory=test_session_factory,
        )

    monkeypatch.setattr(
        "app.chat.agent.runtime.create_pdf_chat_agent",
        create_app_test_pdf_chat_agent,
    )

    async def no_startup_maintenance(
        _app: FastAPI,
        *,
        run_at: datetime,
    ) -> None:
        del run_at
        return None

    # Ordinary request tests do not own daily-maintenance behavior. Keeping that
    # background database task out of the shared app fixture also guarantees its
    # aiosqlite worker cannot outlive the per-test event loop. Startup wiring and
    # failure isolation are exercised directly in test_startup_maintenance.py.
    monkeypatch.setattr("app.main._run_startup_maintenance", no_startup_maintenance)
    test_app = create_app()
    test_app.state.session_factory = test_session_factory

    class NoOpCatalogRefresher:
        def request_refresh(self, provider_id) -> None:
            del provider_id
            return None

        async def run(self) -> None:
            await asyncio.Event().wait()

    # Request tests must not start real provider HTTP discovery. The owned loop,
    # freshness logic, and connection wakeup are covered by focused maintenance
    # tests instead.
    test_app.state.llm_catalog_refresher = NoOpCatalogRefresher()

    async def override_get_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    test_app.dependency_overrides[get_session] = override_get_session
    try:
        async with test_app.router.lifespan_context(test_app):
            yield test_app
    finally:
        test_app.dependency_overrides.clear()
        get_settings.cache_clear()


@pytest_asyncio.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    from httpx import ASGITransport, AsyncClient

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as http_client:
        yield http_client


@pytest.fixture
def app_factory(
    session_factory: async_sessionmaker[AsyncSession],
) -> AppTestFactory:
    from tests.app.factories import AppTestFactory

    return AppTestFactory(session_factory)


@pytest.fixture
def pdf_bytes() -> bytes:
    import pymupdf

    document = pymupdf.open()
    try:
        document.new_page(width=360, height=400)
        return document.tobytes()
    finally:
        document.close()


def _enable_sqlite_foreign_keys(dbapi_connection, connection_record) -> None:
    del connection_record
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


@pytest.fixture(autouse=True)
def _capture_application_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    install_telemetry_capture(monkeypatch)
