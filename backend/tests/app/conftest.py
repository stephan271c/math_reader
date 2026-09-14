from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

_BUILTIN_LLM_PROVIDERS = (
    ("zai", "Z.ai", "zai", "https://api.z.ai/api/paas/v4", "remote"),
    ("openai", "OpenAI", "openai", "https://api.openai.com/v1", "remote"),
    ("openai-compatible", "OpenAI-compatible", "openai_compatible", None, "manual"),
    (
        "openrouter",
        "OpenRouter",
        "openrouter",
        "https://openrouter.ai/api/v1",
        "remote",
    ),
    (
        "opencode",
        "OpenCode Zen",
        "openai_compatible",
        "https://opencode.ai/zen/v1",
        "remote",
    ),
    ("anthropic", "Anthropic", "anthropic", "https://api.anthropic.com/v1", "remote"),
    ("deepseek", "DeepSeek", "openai_compatible", "https://api.deepseek.com", "remote"),
    ("xai", "xAI", "openai_compatible", "https://api.x.ai/v1", "remote"),
    ("groq", "Groq", "openai_compatible", "https://api.groq.com/openai/v1", "remote"),
    (
        "mistral",
        "Mistral AI",
        "openai_compatible",
        "https://api.mistral.ai/v1",
        "remote",
    ),
    (
        "together_ai",
        "Together AI",
        "openai_compatible",
        "https://api.together.xyz/v1",
        "remote",
    ),
    (
        "cerebras",
        "Cerebras",
        "openai_compatible",
        "https://api.cerebras.ai/v1",
        "remote",
    ),
)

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
    postgres_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    from app.llm_registry.models import LlmProvider

    async with postgres_session_factory() as session:
        await session.execute(
            LlmProvider.__table__.insert(),
            [
                {
                    "slug": slug,
                    "display_name": display_name,
                    "adapter_family": adapter_family,
                    "default_base_url": default_base_url,
                    "discovery_capability": discovery_capability,
                }
                for (
                    slug,
                    display_name,
                    adapter_family,
                    default_base_url,
                    discovery_capability,
                ) in _BUILTIN_LLM_PROVIDERS
            ],
        )
        await session.commit()

    yield postgres_session_factory


@pytest.fixture
def captured_document_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> CapturedDocumentTasks:
    import threading
    from uuid import UUID

    from tests.app.task_captures import CapturedDocumentTasks

    captures = CapturedDocumentTasks()

    def enqueue_metadata(*, args, queue, headers, task_id):
        from tests.app.task_captures import MetadataTaskCall

        if captures.metadata_failure is not None:
            raise captures.metadata_failure
        document_id, reference, attempt_id = args
        captures.metadata_calls.append(
            MetadataTaskCall(
                document_id=str(document_id),
                expected_generation_id=str(headers["pipeline_generation_id"]),
                extraction_config_reference=reference,
                attempt_id=str(attempt_id),
                parent_request_id=headers.get("parent_request_id"),
            )
        )

    from app.document_pipeline.task_names import DOCUMENT_METADATA_TASK_NAME
    from tests.app.task_publication import patch_task_publication

    patch_task_publication(monkeypatch, DOCUMENT_METADATA_TASK_NAME, enqueue_metadata)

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
    from app.chat.agent.checkpointer import create_memory_checkpointer
    from app.chat.runs.mutation import ChatMutationAuthority
    from app.chat.runs.retained import RetainedChatRunManager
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

    @asynccontextmanager
    async def generate_memory_checkpointer():
        yield create_memory_checkpointer()

    monkeypatch.setattr(
        "app.chat.agent.runtime.generate_checkpointer",
        generate_memory_checkpointer,
    )

    async def no_startup_maintenance(
        _app: FastAPI,
        *,
        run_at: datetime,
    ) -> None:
        del run_at
        return None

    # Ordinary request tests do not own daily-maintenance behavior. Startup wiring
    # and failure isolation are exercised directly in test_startup_maintenance.py.
    monkeypatch.setattr("app.main._run_startup_maintenance", no_startup_maintenance)

    async def no_external_source_scheduling(_scheduler) -> None:
        return None

    # Request tests own preferences and HTTP behavior, not broker publication.
    # The real scheduler lifecycle is covered by external_sources/test_scheduler.py.
    monkeypatch.setattr(
        "app.main.ExternalSourceScheduler.start", no_external_source_scheduling
    )
    test_app = create_app()
    test_app.state.session_factory = test_session_factory
    test_app.state.chat_mutation_authority = ChatMutationAuthority(test_session_factory)
    test_app.state.retained_chat_run_manager = RetainedChatRunManager(
        test_app.state.chat_mutation_authority
    )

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


@pytest.fixture(autouse=True)
def _capture_application_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.app.observability.recording import install_telemetry_capture

    install_telemetry_capture(monkeypatch)
