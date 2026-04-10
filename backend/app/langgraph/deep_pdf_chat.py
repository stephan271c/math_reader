from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypedDict, cast
from uuid import UUID

from deepagents import create_deep_agent
from deepagents.middleware.subagents import SubAgent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt.tool_node import ToolRuntime
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.langgraph.scope import ChatScope, extract_scope
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus
from app.repositories.projects import ProjectsRepository
from app.schemas.selection import SelectionRunRequest
from app.services.retrieval import RetrievalResult, RetrievalService
from app.services.selection_resolution import SelectionResolutionService


class RectInput(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageInput(TypedDict):
    page_index: int
    rects: list[RectInput]


class SelectionInput(TypedDict):
    document_id: str
    pages: list[SelectionPageInput]
    text: str


class SelectionToolResult(TypedDict, total=False):
    selection_available: bool
    message: str
    document_id: str
    matched_page_index: int
    matched_page_indices: list[int]
    matched_block_indices: list[int]
    matched_blocks_by_page: list[dict[str, Any]]
    snippet: str
    source_offsets: dict[str, Any] | None
    text_match_score: float


@dataclass(slots=True)
class DocumentSummary:
    id: str
    title: str
    status: str
    has_ocr: bool


class PdfChatContext(TypedDict):
    project_id: str
    document_ids: list[str]
    selection: SelectionInput | None


class EchoChatModel(BaseChatModel):
    """Deterministic test model for subprocess-based server smoke tests."""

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
    ):
        del tools, tool_choice, kwargs
        return self


def create_chat_model(
    *,
    settings: Settings | None = None,
    model: str | BaseChatModel | None = None,
    config: RunnableConfig | None = None,
) -> BaseChatModel:
    if isinstance(model, BaseChatModel):
        return model

    settings = settings or get_settings()
    if settings.pdf_chat_test_mode == "echo":
        return EchoChatModel()

    configurable = config.get("configurable", {}) if config else {}
    frontend_model = configurable.get("agentModel")
    frontend_api_key = configurable.get("agentApiKey")
    frontend_base_url = configurable.get("agentBaseUrl")

    model_name = frontend_model or model
    if not model_name:
        raise ValueError("A model name must be provided from the frontend configuration.")
    
    api_key = frontend_api_key
    if not api_key:
        raise ValueError("An API key must be provided from the frontend configuration.")
        
    base_url = frontend_base_url

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        timeout=settings.llm_timeout_seconds,
        temperature=0.0,
        max_retries=3,
        use_responses_api=False,
        default_headers={
            "HTTP-Referer": "https://github.com/arxiv-coding-agent",
            "X-Title": "Math Reader",
        },
    )


def extract_selection(config: RunnableConfig | None) -> SelectionInput | None:
    configurable = (config or {}).get("configurable") or {}
    raw_selection = configurable.get("selection")
    if raw_selection is None:
        return None
    if not isinstance(raw_selection, dict):
        raise ValueError("Configured selection must be an object when provided.")
    return cast(SelectionInput, raw_selection)


def context_to_scope(context: PdfChatContext) -> ChatScope:
    return ChatScope(
        project_id=UUID(context["project_id"]),
        document_ids=[UUID(document_id) for document_id in context["document_ids"]],
    )


async def load_scope_documents(*, session: AsyncSession, scope: ChatScope) -> list[Document]:
    projects = ProjectsRepository(session)
    project = await projects.get(scope.project_id)
    if project is None:
        raise ValueError("Configured project does not exist.")

    documents = await projects.list_documents(scope.project_id)
    if not scope.document_ids:
        return documents

    allowed_ids = {document.id for document in documents}
    missing = [str(document_id) for document_id in scope.document_ids if document_id not in allowed_ids]
    if missing:
        raise ValueError(f"Documents are not linked to the configured project: {', '.join(missing)}")

    selected_ids = set(scope.document_ids)
    return [document for document in documents if document.id in selected_ids]


async def list_scope_documents_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
) -> list[DocumentSummary]:
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
    return [
        DocumentSummary(
            id=str(document.id),
            title=document.title,
            status=document.status.value,
            has_ocr=bool(document.artifact and document.artifact.ocr_markdown),
        )
        for document in documents
    ]


async def retrieve_scoped_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        retrieval_results = await RetrievalService(session).retrieve(
            query=query,
            document_ids=[document.id for document in documents],
            limit=limit,
        )
    return [_serialize_retrieval_result(item) for item in retrieval_results]


async def resolve_active_selection_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    selection: SelectionInput | None,
) -> SelectionToolResult:
    if selection is None:
        return {
            "selection_available": False,
            "message": "No active PDF selection is available for this turn.",
        }

    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        selection_document_id = UUID(selection["document_id"])
        available_ids = {document.id for document in documents}
        if selection_document_id not in available_ids:
            raise ValueError("Selected document is not in the configured chat scope.")

        statement_ready = {DocumentStatus.ocr_ready, DocumentStatus.chunks_pending, DocumentStatus.indexed}
        document = next(document for document in documents if document.id == selection_document_id)
        if document.status not in statement_ready:
            raise ValueError("Selected document is not ready for selection-based chat.")

        payload = SelectionRunRequest.model_validate(selection)
        resolved = SelectionResolutionService().resolve(document=document, selection=payload)

    return {
        "selection_available": True,
        "document_id": str(resolved["document_id"]),
        "matched_page_index": resolved["matched_page_index"],
        "matched_page_indices": resolved["matched_page_indices"],
        "matched_block_indices": resolved["matched_block_indices"],
        "matched_blocks_by_page": resolved["matched_blocks_by_page"],
        "snippet": resolved["snippet"],
        "source_offsets": resolved["source_offsets"],
        "text_match_score": resolved["text_match_score"],
    }


async def get_document_context_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    scope: ChatScope,
    document_id: str,
    chunk_id: str | None = None,
    max_chars: int = 1200,
) -> dict[str, Any]:
    requested_document_id = UUID(document_id)
    async with session_factory() as session:
        documents = await load_scope_documents(session=session, scope=scope)
        available_ids = {document.id for document in documents}
        if requested_document_id not in available_ids:
            raise ValueError("Requested document is not in the configured chat scope.")

        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == requested_document_id)
        )
        if document is None:
            raise ValueError("Requested document does not exist.")

    if chunk_id:
        chunk = next((item for item in document.chunks if item.chunk_id == chunk_id), None)
        if chunk is None:
            raise ValueError(f"Chunk '{chunk_id}' was not found for the requested document.")
        return {
            "document_id": str(document.id),
            "title": document.title,
            "chunk_id": chunk.chunk_id,
            "text": chunk.text[:max_chars],
            "source_offsets": chunk.source_offsets,
            "metadata": chunk.metadata_json,
        }

    markdown = document.artifact.ocr_markdown if document.artifact else None
    if markdown:
        return {
            "document_id": str(document.id),
            "title": document.title,
            "content_type": "ocr_markdown",
            "text": markdown[:max_chars],
        }

    preview_chunks = [
        {
            "chunk_id": item.chunk_id,
            "text": item.text[: min(max_chars, 400)],
            "source_offsets": item.source_offsets,
            "metadata": item.metadata_json,
        }
        for item in document.chunks[:3]
    ]
    return {
        "document_id": str(document.id),
        "title": document.title,
        "content_type": "chunks",
        "chunks": preview_chunks,
    }


def build_pdf_chat_tools(
    *,
    session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_session_factory,
) -> list[Any]:
    @tool
    async def list_scoped_documents(
        runtime: ToolRuntime,
    ) -> list[dict[str, Any]]:
        """List the documents available in the current project/document scope."""
        scope = context_to_scope(cast(PdfChatContext, runtime.context))
        documents = await list_scope_documents_impl(
            session_factory=session_factory_provider(),
            scope=scope,
        )
        return [
            {
                "id": document.id,
                "title": document.title,
                "status": document.status,
                "has_ocr": document.has_ocr,
            }
            for document in documents
        ]

    @tool
    async def retrieve_scoped_context(
        query: str,
        runtime: ToolRuntime,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant chunk or OCR snippets for a query within the current scope."""
        scope = context_to_scope(cast(PdfChatContext, runtime.context))
        return await retrieve_scoped_context_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            query=query,
            limit=limit,
        )

    @tool
    async def inspect_active_selection(
        runtime: ToolRuntime,
    ) -> SelectionToolResult:
        """Inspect the active PDF selection from the current chat turn, if one was provided."""
        context = cast(PdfChatContext, runtime.context)
        scope = context_to_scope(context)
        return await resolve_active_selection_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            selection=context["selection"],
        )

    @tool
    async def get_document_context(
        document_id: str,
        runtime: ToolRuntime,
        chunk_id: str | None = None,
        max_chars: int = 1200,
    ) -> dict[str, Any]:
        """Fetch detailed OCR or chunk context for a scoped document."""
        scope = context_to_scope(cast(PdfChatContext, runtime.context))
        return await get_document_context_impl(
            session_factory=session_factory_provider(),
            scope=scope,
            document_id=document_id,
            chunk_id=chunk_id,
            max_chars=max_chars,
        )

    return [
        list_scoped_documents,
        retrieve_scoped_context,
        inspect_active_selection,
        get_document_context,
    ]


def create_pdf_deep_agent(
    *,
    model: str | BaseChatModel | None = None,
    config: RunnableConfig | None = None,
    session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_session_factory,
):
    resolved_model = create_chat_model(model=model, config=config)
    tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    research_subagent: SubAgent = {
        "name": "pdf_researcher",
        "description": (
            "Delegate focused evidence gathering over the scoped PDF collection. "
            "Use for multi-step retrieval, cross-document comparison, or collecting detailed support."
        ),
        "system_prompt": (
            "You are a focused PDF research assistant. Gather evidence from the scoped document tools, "
            "keep notes in the state-backed filesystem when useful, and return concise factual findings. "
            "Do not answer beyond the evidence in the current project scope."
        ),
        "tools": tools,
    }
    system_prompt = (
        "You are an expert assistant for answering questions about scoped PDF documents.\n\n"
        "Ground every answer in the available project/document scope.\n"
        "Use `retrieve_scoped_context` as the primary evidence-gathering tool.\n"
        "Use `inspect_active_selection` whenever the user refers to selected text, highlights, or 'this snippet'.\n"
        "Use `get_document_context` for deeper inspection of a specific document or chunk.\n"
        "Use `list_scoped_documents` when you need to understand which documents are available.\n"
        "Delegate complex evidence gathering to `pdf_researcher` when it will keep the main reasoning thread cleaner.\n"
        "Do not rely on shell execution. Use the state-backed filesystem only for temporary notes."
    )
    return create_deep_agent(
        model=resolved_model,
        tools=tools,
        system_prompt=system_prompt,
        subagents=[research_subagent],
        context_schema=PdfChatContext,
    )


def get_pdf_deep_agent(config: RunnableConfig | None = None):
    return create_pdf_deep_agent(config=config)


def _serialize_retrieval_result(item: RetrievalResult) -> dict[str, Any]:
    return {
        "document_id": str(item.document_id),
        "chunk_id": item.chunk_id,
        "score": item.score,
        "text": item.text,
    }


def _last_user_message_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
    return ""


__all__ = [
    "RectInput",
    "PdfChatContext",
    "SelectionInput",
    "build_pdf_chat_tools",
    "context_to_scope",
    "create_chat_model",
    "create_pdf_deep_agent",
    "extract_selection",
    "get_pdf_deep_agent",
    "get_document_context_impl",
    "list_scope_documents_impl",
    "load_scope_documents",
    "resolve_active_selection_impl",
    "retrieve_scoped_context_impl",
]
