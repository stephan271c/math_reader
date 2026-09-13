from __future__ import annotations

from contextlib import asynccontextmanager
import json
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import select

from app.document_pipeline.task_names import (
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from tests.app.task_publication import patch_task_publication

from app.document_pipeline.state import (
    DocumentPipelineStateService,
    statement_extraction_progress,
)
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.tasks import process_document_statements
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentStatementExtractionCheckpoint,
)
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
    reference_from_admitted_config,
)
from app.api.extraction_config import resolve_request_extraction_config
from app.core.config import get_settings
from app.llm_registry.contracts import ApiKeySecret, ApiProtocol, ProviderModelRef
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    connection_capability_identity,
    encode_model_capabilities,
    manual_capability_source_revision,
    protocol_capability_fact,
)
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
)
from app.llm_registry.schemas import TaskSelectionUpdate
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind
from app.ingestion.schemas import ExtractionPipelineConfig
from app.llm_registry.secret_store import LlmApiKeySecretStore
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import PipelineTaskOutcome
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.normalization import ExtractionOutputContractError
from tests.app.apply_async_capture import ApplyAsyncCapture
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.ocr_fixtures import canonical_ocr_payload
from tests.redis_support import redis_server_url as redis_server_url


async def _generation(session_factory, document_id: UUID) -> UUID:
    async with session_factory() as session:
        generation_id = await session.scalar(
            select(Document.pipeline_generation_id).where(Document.id == document_id)
        )
    assert generation_id is not None
    return generation_id


async def _model_reference(
    session_factory,
    *,
    document_id: UUID | None = None,
    api_key: str,
    model: str,
    provider: str,
    base_url: str,
    chunk_limit: int,
    api_protocol: ApiProtocol = "chat_completions",
) -> dict[str, str | int | None]:
    del document_id
    async with session_factory() as session:
        provider_row = await session.scalar(
            select(LlmProvider).where(LlmProvider.slug == provider)
        )
        assert provider_row is not None
        secrets = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
        connection = await session.get(LlmProviderConnection, provider_row.slug)
        if connection is None:
            connection = LlmProviderConnection(
                provider_slug=provider_row.slug,
                base_url_override=base_url,
                api_key_ciphertext=secrets.seal(ApiKeySecret(api_key)).storage_value(),
                enabled=True,
            )
            session.add(connection)
        else:
            connection.base_url_override = base_url
            connection.api_key_ciphertext = secrets.seal(
                ApiKeySecret(api_key)
            ).storage_value()
            connection.enabled = True
        model_row = await session.scalar(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_slug == provider_row.slug,
                LlmProviderModel.remote_model_id == model,
            )
        )
        if model_row is None:
            model_row = LlmProviderModel(
                provider_slug=provider_row.slug,
                remote_model_id=model,
                display_name=model,
                api_protocol=api_protocol,
                capability_hints=encode_model_capabilities(
                    protocol_capability_fact(
                        protocol=api_protocol,
                        source=CapabilitySourceRef(
                            "manual_validation",
                            manual_capability_source_revision(
                                provider_slug=provider,
                                remote_model_id=model,
                                protocol=api_protocol,
                                connection_identity=connection_capability_identity(
                                    provider_slug=provider,
                                    effective_base_url=base_url,
                                    credential_ciphertext=connection.api_key_ciphertext,
                                ),
                            ),
                        ),
                    )
                ),
                discovery_source="manual",
            )
            session.add(model_row)
        await session.commit()
        return ExtractionConfigReference(
            model_ref=ProviderModelRef(
                provider_slug=provider_row.slug,
                remote_model_id=model_row.remote_model_id,
            ),
            chunk_limit=chunk_limit,
            api_protocol=api_protocol,
            reasoning_control_kind=None,
        ).to_task_arg()


async def test_manual_openai_compatible_reference_lowers_to_litellm_provider(
    session_factory,
) -> None:
    reference = await _model_reference(
        session_factory,
        api_key="manual-key",
        model="private/model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
    )

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=get_settings(),
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.provider == "custom_openai"
    assert resolved.adapter_family == "openai_compatible"
    assert resolved.model == "private/model"


async def test_captured_reference_ignores_unrelated_malformed_environment_route(
    session_factory,
) -> None:
    reference = await _model_reference(
        session_factory,
        api_key="manual-key",
        model="captured/manual-model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
    )
    settings = get_settings().model_copy(
        update={
            "app_extraction_llm_provider": "openai-compatible",
            "app_extraction_llm_model": "unrelated/environment-model",
            "app_extraction_llm_api_key": "unused-environment-key",
            "app_extraction_llm_reasoning_effort": "invalid-effort",
        }
    )

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=settings,
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.model == "captured/manual-model"
    assert resolved.api_key == "manual-key"


async def test_worker_resolves_stale_responses_extraction_reference(
    session_factory,
) -> None:
    reference = await _model_reference(
        session_factory,
        api_key="manual-key",
        model="responses/model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
        api_protocol="responses",
    )
    async with session_factory() as session:
        model = await session.get(
            LlmProviderModel,
            ("openai-compatible", "responses/model"),
        )
        assert model is not None
        await session.delete(model)
        await session.commit()

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=get_settings(),
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.model == "responses/model"
    assert resolved.api_protocol == "responses"


async def test_worker_resolves_captured_chat_protocol_after_model_deletion(
    session_factory,
) -> None:
    reference = await _model_reference(
        session_factory,
        api_key="manual-key",
        model="deleted/chat-model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
    )
    async with session_factory() as session:
        model = await session.get(
            LlmProviderModel,
            ("openai-compatible", "deleted/chat-model"),
        )
        assert model is not None
        await session.delete(model)
        await session.commit()

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=get_settings(),
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.model == "deleted/chat-model"
    assert resolved.provider == "custom_openai"


async def test_worker_preserves_captured_protocol_after_catalog_refresh(
    session_factory,
) -> None:
    reference = await _model_reference(
        session_factory,
        api_key="manual-key",
        model="changed/protocol-model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
    )
    async with session_factory() as session:
        model = await session.get(
            LlmProviderModel,
            ("openai-compatible", "changed/protocol-model"),
        )
        assert model is not None
        model.api_protocol = "responses"
        await session.commit()

    resolved = await ExtractionConfigResolver(
        session_factory,
        settings=get_settings().model_copy(
            update={
                "app_extraction_llm_model": "unrelated/environment-model",
                "app_extraction_llm_reasoning_effort": "invalid-effort",
            }
        ),
    ).resolve_task_reference(reference, document_id=uuid4())

    assert resolved.api_protocol == "chat_completions"


async def test_responses_selection_reaches_queue_worker_and_responses_endpoint(
    session_factory,
    redis_server_url,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    markdown = "Theorem 1. Tiny source chunk."
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=canonical_ocr_payload(markdown, index=1),
        alignment_ready=True,
    )
    await _model_reference(
        session_factory,
        api_key="manual-key",
        model="responses/vertical-model",
        provider="openai-compatible",
        base_url="https://llm.example.test/v1",
        chunk_limit=10_000,
        api_protocol="responses",
    )
    task_settings = get_settings().model_copy(
        update={
            "app_extraction_llm_model": None,
            "app_extraction_llm_api_key": None,
            "app_extraction_concurrency": 1,
            "app_extraction_delay_seconds": 0,
            "app_extraction_success_cooldown_seconds": 0,
            "redis_url": redis_server_url,
        }
    )
    async with session_factory() as session:
        model = await session.get(
            LlmProviderModel,
            ("openai-compatible", "responses/vertical-model"),
        )
        assert model is not None
        model.enabled = True
        await session.commit()
        await LlmTaskRouter(session).update_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            TaskSelectionUpdate(
                providerSlug="openai-compatible",
                remoteModelId="responses/vertical-model",
            ),
            settings=task_settings,
        )
        admitted = await resolve_request_extraction_config(
            ExtractionPipelineConfig(chunk_limit=10_000),
            session=session,
            settings=task_settings,
        )
        assert admitted is not None
        reference = reference_from_admitted_config(admitted)

    apply_async = ApplyAsyncCapture()
    patch_task_publication(monkeypatch, DOCUMENT_STATEMENTS_TASK_NAME, apply_async)
    generation_id = await _generation(session_factory, document_id)
    dispatch = await pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        task_settings,
    ).dispatch_statements(
        document_id,
        reference,
        expected_generation_id=generation_id,
        parent_request_id=None,
    )
    assert apply_async.args[0] == document_id
    published_reference = apply_async.args[1]
    assert published_reference["api_protocol"] == "responses"
    assert apply_async.headers == {"pipeline_generation_id": generation_id}
    assert apply_async.task_id == dispatch.celery_task_id

    async with session_factory() as session:
        model = await session.get(
            LlmProviderModel,
            ("openai-compatible", "responses/vertical-model"),
        )
        assert model is not None
        model.api_protocol = "chat_completions"
        await session.commit()

    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "resp_vertical",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "max_output_tokens": None,
                "model": "responses/vertical-model",
                "output": [
                    {
                        "id": "msg_vertical",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "[]",
                                "annotations": [],
                                "logprobs": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "previous_response_id": None,
                "reasoning": None,
                "store": False,
                "temperature": 1.0,
                "text": {"format": {"type": "text"}},
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "truncation": "disabled",
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                "user": None,
                "metadata": {},
            },
        )

    class _Flow:
        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            correlation,
            extraction_config_reference=None,
        ) -> PipelineTaskOutcome:
            del (
                phase,
                document_id,
                expected_generation_id,
                correlation,
                extraction_config_reference,
            )
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline_tasks,
        "_build_document_pipeline_flow",
        lambda *args, **kwargs: _Flow(),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        from langchain_openai import ChatOpenAI as RealChatOpenAI

        monkeypatch.setattr(
            "doc_processing.llm_io.text_generation.ChatOpenAI",
            lambda **kwargs: RealChatOpenAI(
                **kwargs,
                http_async_client=client,
            ),
        )
        outcome = await process_document_statements(
            document_id,
            published_reference,
            expected_generation_id=generation_id,
            settings=task_settings,
            session_factory=session_factory,
            correlation=CorrelationSnapshot(
                celery_task_id=dispatch.celery_task_id,
                document_id=document_id,
                pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION.value,
            ),
        )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert [request.url.path for request in requests] == ["/v1/responses"]
    assert all("/chat/completions" not in request.url.path for request in requests)


async def test_run_document_statements_task_uses_task_scoped_session_factory(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {"entries": 0, "exits": 0}

    @asynccontextmanager
    async def fake_context():
        captured["entries"] += 1
        try:
            yield session_factory
        finally:
            captured["exits"] += 1

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend=None
        ) -> None:
            assert settings is pipeline_tasks.settings
            captured["service_factory"] = session_factory_arg
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            expected_task_id=None,
            correlation=None,
            request_admission=None,
        ):
            captured["document_id"] = document_id
            captured["pipeline_generation_id"] = expected_generation_id
            captured["config_model"] = config.extraction.model
            captured["service_correlation"] = correlation
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
                captured["task_id_when_service_called"] = (
                    document.statement_extraction_task_id
                )
                captured["lease_active_when_service_called"] = (
                    document.statement_extraction_active
                )
            return {"resolved_statements": {"statements": [], "summary": {}}}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    class _FakeFlow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            captured["flow_session_factory"] = session_factory_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference=None,
            expected_generation_id=None,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_pipeline_generation_id"] = expected_generation_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    extraction_model_ref = await _model_reference(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None

    outcome = await pipeline_tasks._run_document_statements_task(
        document_id,
        extraction_model_ref,
        expected_generation_id=document.pipeline_generation_id,
        correlation=CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="statement-task-1",
            pipeline_phase="statement_extraction",
            parent_request_id="req_parent",
        ),
    )

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_model"] == "openrouter/owl-alpha"
    assert captured["service_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        celery_task_id="statement-task-1",
        pipeline_phase="statement_extraction",
        parent_request_id="req_parent",
    )
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["task_id_when_service_called"] == "statement-task-1"
    assert captured["lease_active_when_service_called"] is True
    assert captured["flow_session_factory"] is session_factory
    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] is None
    assert captured["flow_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        celery_task_id="statement-task-1",
        pipeline_phase="statement_extraction",
        parent_request_id="req_parent",
    )
    assert outcome == PipelineTaskOutcome.COMPLETED

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statements_pending
        assert document.statement_extraction_task_id is None
        assert document.statement_extraction_lease_expires_at is None


async def test_process_document_statements_task_delegates_config_and_continues_flow(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {}

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend=None
        ) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            expected_task_id=None,
            correlation=None,
            request_admission=None,
        ):
            captured["document_id"] = document_id
            captured["pipeline_generation_id"] = expected_generation_id
            captured["chunk_limit"] = config.extraction_chunk_limit
            captured["api_key"] = config.extraction.api_key
            captured["model"] = config.extraction.model
            captured["retries_after_initial"] = config.extraction.retries_after_initial
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id,
                    DocumentStatus.chunks_pending,
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            return {"resolved_statements": {"statements": [], "summary": {}}}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    class _FakeFlow:
        def __init__(
            self,
            session_factory_arg,
            statement_publisher,
            prepared_rag_dispatcher,
        ) -> None:
            del statement_publisher, prepared_rag_dispatcher
            captured["flow_session_factory"] = session_factory_arg

        async def continue_after(
            self,
            phase,
            *,
            document_id,
            extraction_config_reference=None,
            expected_generation_id=None,
            correlation,
        ) -> PipelineTaskOutcome:
            captured["flow_phase"] = phase
            captured["flow_document_id"] = document_id
            captured["flow_pipeline_generation_id"] = expected_generation_id
            captured["flow_extraction_config_reference"] = extraction_config_reference
            captured["flow_correlation"] = correlation
            return PipelineTaskOutcome.SKIPPED

    monkeypatch.setattr("app.document_pipeline.tasks.DocumentPipelineFlow", _FakeFlow)

    extraction_model_ref = await _model_reference(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    outcome = await process_document_statements(
        document_id,
        extraction_model_ref,
        expected_generation_id=await _generation(session_factory, document_id),
        settings=pipeline_tasks.settings,
        session_factory=session_factory,
    )

    assert captured["document_id"] == document_id
    assert captured["chunk_limit"] == 10000
    assert captured["api_key"] == "frontend-key"
    assert captured["model"] == "openrouter/owl-alpha"
    assert captured["retries_after_initial"] == (
        pipeline_tasks.settings.llm_retries_after_initial
    )
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["flow_session_factory"] is session_factory
    assert captured["flow_phase"] == PipelinePhase.STATEMENT_EXTRACTION
    assert captured["flow_document_id"] == document_id
    assert captured["flow_extraction_config_reference"] is None
    assert captured["flow_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="statement_extraction",
    )
    assert outcome == PipelineTaskOutcome.SKIPPED

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending


async def test_process_document_statements_task_does_not_enqueue_rag_when_extraction_fails(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    captured: dict[str, object] = {}

    class _FailingService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend=None
        ) -> None:
            del session_factory_arg
            assert settings is pipeline_tasks.settings

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            expected_task_id=None,
            correlation=None,
            request_admission=None,
        ):
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    extraction_model_ref = await _model_reference(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            document_id,
            extraction_model_ref,
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    assert "flow_called" not in captured
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_preserves_failed_statement_progress(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()

    class _FailingService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend=None
        ) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            expected_task_id=None,
            correlation=None,
            request_admission=None,
        ):
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_processing_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(completed=5, total=15),
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    extraction_model_ref = await _model_reference(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            document_id,
            extraction_model_ref,
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed
        assert document.processing_progress_json == {
            "phase": "statement_extraction",
            "completed": 5,
            "total": 15,
        }


async def test_output_contract_failure_is_resumable_with_fresh_missing_chunk_budget(
    session_factory,
    redis_server_url,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "Theorem 1. First statement.\n\nTheorem 2. Second statement."
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=canonical_ocr_payload(markdown, index=1),
        alignment_ready=True,
    )
    provider_calls = {"first": 0, "second": 0}
    flow_calls: list[tuple[PipelinePhase, UUID]] = []
    second_statement = {
        "type": "Theorem",
        "author_label": "2",
        "system_number": "2",
        "inferred": False,
        "statement": "Theorem 2. Second statement.",
        "proof": None,
        "equations": [],
        "references": [],
    }

    class _Completion:
        def __init__(self, content: str) -> None:
            self.content = content

        def model_dump(self) -> dict[str, object]:
            return {
                "model": "provider/test-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": self.content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }

    async def fake_acompletion(**kwargs):
        source = kwargs["messages"][1]["content"]
        if "First" in source:
            provider_calls["first"] += 1
            return _Completion("[]")
        provider_calls["second"] += 1
        if provider_calls["second"] == 1:
            return _Completion("[")
        return _Completion(json.dumps([second_statement]))

    class _Flow:
        async def continue_after(
            self,
            phase,
            *,
            document_id,
            expected_generation_id,
            correlation,
            extraction_config_reference=None,
        ) -> PipelineTaskOutcome:
            del expected_generation_id, correlation, extraction_config_reference
            flow_calls.append((phase, document_id))
            return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: fake_acompletion,
    )
    monkeypatch.setattr(
        pipeline_tasks,
        "_build_document_pipeline_flow",
        lambda *args, **kwargs: _Flow(),
    )
    task_settings = pipeline_tasks.settings.model_copy(
        update={
            "app_extraction_concurrency": 1,
            "app_extraction_delay_seconds": 0,
            "app_extraction_success_cooldown_seconds": 0,
            "redis_url": redis_server_url,
        }
    )

    async def config_reference(api_key: str) -> dict[str, str | int | None]:
        return await _model_reference(
            session_factory,
            document_id=document_id,
            api_key=api_key,
            model="provider/test-model",
            provider="openai",
            base_url="https://provider.example.test/v1",
            chunk_limit=30,
        )

    generation_id = await _generation(session_factory, document_id)
    with pytest.raises(ExtractionOutputContractError):
        await process_document_statements(
            document_id,
            await config_reference("first-invocation-key"),
            expected_generation_id=generation_id,
            settings=task_settings,
            session_factory=session_factory,
        )

    assert provider_calls == {"first": 1, "second": 1}
    assert flow_calls == []
    async with session_factory() as session:
        failed_document = await session.get(Document, document_id)
        assert failed_document is not None
        assert failed_document.status == DocumentStatus.statement_failed
        assert failed_document.processing_progress_json == {
            "phase": "statement_extraction",
            "completed": 1,
            "total": 2,
        }
        failed_parts = list(
            await session.scalars(
                select(DocumentStatementExtractionCheckpoint).where(
                    DocumentStatementExtractionCheckpoint.document_id == document_id
                )
            )
        )
        assert {part.chunk_id for part in failed_parts} == {"chunk_001", "chunk_002"}
        assert (
            next(
                part for part in failed_parts if part.chunk_id == "chunk_001"
            ).normalized_result_json
            is not None
        )
        failed_part = next(
            part for part in failed_parts if part.chunk_id == "chunk_002"
        )
        assert failed_part.normalized_result_json is None
        assert failed_part.raw_responses is not None
        assert (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all() == []
        assert (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all() == []

    outcome = await process_document_statements(
        document_id,
        await config_reference("resume-invocation-key"),
        expected_generation_id=generation_id,
        settings=task_settings,
        session_factory=session_factory,
    )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert provider_calls == {"first": 1, "second": 2}
    assert flow_calls == [(PipelinePhase.STATEMENT_EXTRACTION, document_id)]
    async with session_factory() as session:
        resumed_document = await session.get(Document, document_id)
        assert resumed_document is not None
        assert resumed_document.status == DocumentStatus.chunks_pending
        resumed_parts = list(
            await session.scalars(
                select(DocumentStatementExtractionCheckpoint)
                .where(DocumentStatementExtractionCheckpoint.document_id == document_id)
                .order_by(DocumentStatementExtractionCheckpoint.chunk_id)
            )
        )
        assert resumed_parts == []
        stored_statements = list(
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        )
        assert [statement.statement_text for statement in stored_statements] == [
            "Theorem 2. Second statement."
        ]


async def test_process_document_statements_task_marks_failed_on_config_resolution_failure(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document()
    with pytest.raises(ValueError, match="requires an execution reference"):
        await process_document_statements(
            document_id,
            None,
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_marks_indexing_failed_when_flow_enqueue_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="# Parsed OCR",
        blocks=canonical_ocr_payload("# Parsed OCR", index=1),
        alignment_ready=True,
    )
    async with session_factory() as session:
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[
                    {"statement_index": 0, "parts": ["statement"]}
                ],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(
            self, session_factory_arg, *, settings, tex_execution_backend=None
        ) -> None:
            assert settings is pipeline_tasks.settings
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            expected_generation_id: UUID,
            config,
            expected_task_id=None,
            correlation=None,
            request_admission=None,
        ):
            payload = {"statements": [], "summary": {}}
            async with self.session_factory() as session:
                artifact = await session.get(DocumentArtifact, document_id)
                assert artifact is not None
                await DocumentPipelineStateService(session).store_statement_success(
                    document_id=document_id,
                    app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                        payload
                    ),
                    ocr_markdown="# Parsed OCR",
                    expected_ocr_revision=artifact.ocr_revision,
                    expected_generation_id=expected_generation_id,
                )
                await session.commit()
            return {"resolved_statements": payload}

    captured: dict[str, object] = {}

    async def fail_rag_publication(
        _publisher,
        document_id,
        *,
        run_token,
        parent_request_id,
        expected_generation_id,
    ) -> None:
        captured["flow_phase"] = PipelinePhase.RAG
        captured["flow_document_id"] = document_id
        captured["flow_parent_request_id"] = parent_request_id
        captured["flow_run_token"] = run_token
        captured["flow_pipeline_generation_id"] = expected_generation_id
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )
    monkeypatch.setattr(
        CeleryDocumentPipelinePublisher,
        "dispatch_rag",
        fail_rag_publication,
    )

    extraction_model_ref = await _model_reference(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    try:
        await process_document_statements(
            document_id,
            extraction_model_ref,
            expected_generation_id=await _generation(session_factory, document_id),
            settings=pipeline_tasks.settings,
            session_factory=session_factory,
        )
    except ConnectionError as exc:
        assert str(exc) == "Redis is unavailable."
    else:
        raise AssertionError("Expected RAG enqueue failure to be re-raised.")

    assert captured["flow_phase"] == PipelinePhase.RAG
    assert captured["flow_document_id"] == document_id
    assert captured["flow_parent_request_id"] is None
    assert isinstance(captured["flow_run_token"], UUID)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert document.status == DocumentStatus.indexing_failed
        assert document.rag_indexing_state == RAGIndexingState.interrupted
        assert document.rag_embedding_plan_key is None
        assert document.processing_progress_json is None
        assert chunk is None
