from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any
from uuid import UUID

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy.ext.asyncio import AsyncSession
from typing_extensions import TypedDict

from app.core.config import get_settings
from app.db.session import get_session_factory
from app.models.document import Document
from app.models.enums import DocumentStatus
from app.repositories.projects import ProjectsRepository
from app.schemas.selection import SelectionRunRequest
from app.services.retrieval import RetrievalService
from app.services.selection_resolution import SelectionResolutionService
from app.langgraph.scope import ChatScope, extract_scope


class RectInput(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionInput(TypedDict):
    document_id: str
    page_index: int
    rects: list[RectInput]
    text: str


class RetrievalSnippet(TypedDict):
    document_id: str
    chunk_id: str
    score: float
    text: str


class PdfChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    selection: SelectionInput | None
    selection_context: dict[str, Any] | None
    retrieved_context: list[RetrievalSnippet]


async def _load_context(state: PdfChatState, config: RunnableConfig) -> PdfChatState:
    scope = extract_scope(config)
    user_query = _last_user_message_text(state.get("messages", []))
    async with get_session_factory()() as session:
        documents = await _load_scope_documents(session=session, scope=scope)
        selection_context = await _resolve_selection(
            documents=documents,
            selection=state.get("selection"),
        )
        retrieval_results = await RetrievalService(session).retrieve(
            query=user_query,
            document_ids=[document.id for document in documents],
            limit=5,
        )

    return {
        "selection": None,
        "selection_context": selection_context,
        "retrieved_context": [
            {
                "document_id": str(item.document_id),
                "chunk_id": item.chunk_id,
                "score": item.score,
                "text": item.text,
            }
            for item in retrieval_results
        ],
    }


async def _respond(state: PdfChatState) -> PdfChatState:
    settings = get_settings()
    user_query = _last_user_message_text(state.get("messages", []))
    selection_context = state.get("selection_context")
    retrieved_context = state.get("retrieved_context") or []

    lines = [
        settings.stub_assistant_message,
        f"User request: {user_query}",
    ]

    if selection_context:
        lines.extend(
            [
                "",
                "Selection context:",
                f"- Document: {selection_context['document_id']}",
                f"- Page index: {selection_context['matched_page_index']}",
                f"- Snippet: {selection_context['snippet']}",
            ]
        )

    if retrieved_context:
        lines.extend(["", "Retrieved context:"])
        for item in retrieved_context[:3]:
            lines.append(
                f"- [{item['document_id']}] {item['text'][:220]}"
            )
    else:
        lines.extend(["", "Retrieved context:", "- No indexed chunks matched the current scope."])

    return {
        "messages": [AIMessage(content="\n".join(lines))],
        "selection_context": None,
    }


def create_graph(*, checkpointer: object | None = None):
    builder = StateGraph(PdfChatState)
    builder.add_node("load_context", _load_context)
    builder.add_node("respond", _respond)
    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "respond")
    return builder.compile(checkpointer=checkpointer)


graph = create_graph()


def _last_user_message_text(messages: Sequence[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
    raise ValueError("Chat runs require at least one human message.")


async def _load_scope_documents(*, session: AsyncSession, scope: ChatScope) -> list[Document]:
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

    selected = [document for document in documents if document.id in set(scope.document_ids)]
    return selected


async def _resolve_selection(
    *,
    documents: Sequence[Document],
    selection: SelectionInput | None,
) -> dict[str, Any] | None:
    if selection is None:
        return None

    selection_document_id = UUID(selection["document_id"])
    available_ids = {document.id for document in documents}
    if selection_document_id not in available_ids:
        raise ValueError("Selected document is not in the configured chat scope.")

    document = next(document for document in documents if document.id == selection_document_id)
    if document.status not in {DocumentStatus.ocr_ready, DocumentStatus.chunks_pending, DocumentStatus.indexed}:
        raise ValueError("Selected document is not ready for selection-based chat.")

    payload = SelectionRunRequest.model_validate(selection)
    return SelectionResolutionService().resolve(document=document, selection=payload)
