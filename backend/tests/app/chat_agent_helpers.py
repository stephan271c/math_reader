from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.chat.agent.pdf_chat import (
    FixedPdfChatModelResolver,
    PdfChatAgent,
    PdfChatModelResolver,
    _compile_pdf_chat_agent,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.context.selection_types import ChatSelection
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import (
    PdfChatContext,
    PdfChatContextBaseline,
    PdfChatContextBaselineMetadata,
    PdfChatModelCallContext,
    PreparedPdfChatContext,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.rag.models import DocumentChunk
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.ocr_fixtures import canonical_ocr_payload
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


class EchoChatModel(BaseChatModel):
    """Deterministic test-owned model that echoes the latest user message."""

    @property
    def _llm_type(self) -> str:
        return "pdf-chat-echo-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        content = _last_user_message_text(messages)
        generation = ChatGeneration(message=AIMessage(content=f"Echo: {content}"))
        return ChatResult(generations=[generation])

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable:
        del tools, tool_choice, kwargs
        return self


def _last_user_message_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
    return ""


_DEFAULT_CORRELATION_UUID = object()


def create_test_pdf_chat_agent(
    *,
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    middleware: Sequence[AgentMiddleware] = (),
) -> PdfChatAgent:
    """Compile a deterministic graph through the real model resolver boundary."""

    return compile_test_pdf_chat_agent(
        model_resolver=FixedPdfChatModelResolver(model),
        checkpointer=checkpointer,
        session_factory=session_factory,
        middleware=middleware,
    )


def compile_test_pdf_chat_agent(
    *,
    model_resolver: PdfChatModelResolver,
    checkpointer: BaseCheckpointSaver,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    middleware: Sequence[AgentMiddleware] = (),
) -> PdfChatAgent:
    """Compile an internal graph variant from explicit genuine dependencies."""

    resolved_session_factory = session_factory or get_session_factory()
    settings = get_settings()
    return _compile_pdf_chat_agent(
        model_resolver=model_resolver,
        checkpointer=checkpointer,
        session_factory=resolved_session_factory,
        settings=settings,
        tools=build_pdf_chat_tools(
            session_factory=resolved_session_factory,
            settings=settings,
            embedding_runtime=StubEmbeddingRuntime(),
        ),
        middleware=middleware,
    )


def _pdf_chat_context(
    *,
    project_id: str,
    selections: list[ChatSelection] | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    agent_reasoning_effort: str | None = None,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
) -> PdfChatContext:
    del selections, context_baseline
    route_values = (agent_model, agent_provider, agent_base_url)
    if all(value is None for value in route_values):
        route = None
    elif any(value is None for value in route_values):
        raise ValueError("Test agent route overrides must be complete.")
    else:
        route = ResolvedLlmRoute(
            provider_id=UUID(int=1),
            credential_id=UUID(int=2),
            model_id=UUID(int=3),
            provider_slug=agent_provider,
            adapter_family=agent_provider,
            remote_model_id=agent_model,
            base_url=agent_base_url,
            authentication_kind="api_key",
            secret_json={"api_key": agent_api_key or "test-key"},
            reasoning_effort=agent_reasoning_effort,
        )
    return {
        "project_id": project_id,
        "currentPdf": current_pdf.to_metadata(),
        "agentRuntimeOverride": AgentRuntimeOverride(
            resolved_route=route,
        ),
    }


def _pdf_chat_context_baseline(
    *,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
) -> PdfChatContextBaselineMetadata:
    baseline_document_id = current_pdf.document_id

    project_document_snapshots = []
    if baseline_document_id is not None:
        title = current_pdf.name or "Current PDF"
        project_document_snapshots = [
            {
                "id": baseline_document_id,
                "title": title,
                "status": "uploaded",
                "pipeline_generation_id": "test-generation",
                "ocr_revision": 0,
            }
        ]

    return {
        "schemaVersion": 4,
        "projectDocumentSnapshots": project_document_snapshots,
        "initialCurrentPdf": current_pdf.to_metadata(),
    }


def _prepared_pdf_chat_context(
    *,
    project_id: UUID,
    agent_runtime_override: AgentRuntimeOverride = AgentRuntimeOverride(),
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
) -> PreparedPdfChatContext:
    return PreparedPdfChatContext(
        project_id=project_id,
        current_pdf=current_pdf,
        baseline=PdfChatContextBaseline.from_metadata(
            context_baseline or _pdf_chat_context_baseline(current_pdf=current_pdf)
        ),
        agent_runtime_override=agent_runtime_override,
    )


def _pdf_chat_model_call_context(
    *,
    project_id: str,
    selections: list[ChatSelection] | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    agent_reasoning_effort: str | None = None,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
    correlation_request_id: str = "req_pdf_chat_test",
    correlation_thread_id: str | object = _DEFAULT_CORRELATION_UUID,
    correlation_chat_message_id: str | object = _DEFAULT_CORRELATION_UUID,
    correlation_chat_turn_id: str | object = _DEFAULT_CORRELATION_UUID,
) -> PdfChatModelCallContext:
    context: PdfChatModelCallContext = {
        **_pdf_chat_context(
            project_id=project_id,
            selections=selections,
            agent_model=agent_model,
            agent_api_key=agent_api_key,
            agent_provider=agent_provider,
            agent_base_url=agent_base_url,
            agent_reasoning_effort=agent_reasoning_effort,
            current_pdf=current_pdf,
            context_baseline=context_baseline,
        ),
        "correlationRequestId": correlation_request_id,
        "correlationThreadId": _correlation_uuid_or_default(correlation_thread_id),
        "correlationChatMessageId": _correlation_uuid_or_default(
            correlation_chat_message_id
        ),
        "correlationChatTurnId": _correlation_uuid_or_default(correlation_chat_turn_id),
    }
    return context


def _correlation_uuid_or_default(value: str | object) -> str:
    if value is _DEFAULT_CORRELATION_UUID:
        return str(uuid4())
    if not isinstance(value, str):
        raise TypeError("Correlation UUID test value must be a string.")
    return value


async def _seed_ready_document(
    session_factory,
    document_id: str,
    markdown: str | None = None,
) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = markdown or (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = canonical_ocr_payload("Selected text", index=3)
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                search_text="this theorem statement is stored for retrieval",
                source_offsets={"start": 0, "end": 41},
                markdown_start_offset=0,
                markdown_end_offset=41,
                markdown_start_line=1,
                markdown_end_line=2,
                page_indices_json=[0],
                pdf_regions_json=[
                    {
                        "page_index": 0,
                        "page_number": 1,
                        "bbox_2d": [0, 0, 50, 10],
                        "x0": 0,
                        "y0": 0,
                        "x1": 50,
                        "y1": 10,
                        "source": "ocr_block",
                        "confidence": None,
                    }
                ],
                line_regions_json=[],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()
