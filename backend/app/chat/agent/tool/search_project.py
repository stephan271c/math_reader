"""Project-scoped retrieval implementation behind the model-visible tool."""

from __future__ import annotations

import json
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.artifacts import (
    retrieval_citation_refs,
    retrieval_model_result,
    retrieval_source_artifact,
)
from app.chat.agent.tool.document_access import require_project_document
from app.chat.virtual_paths import document_virtual_path
from app.chat.agent.tool.errors import (
    MAX_MODEL_TOOL_ERROR_CHARS,
    ModelToolUnavailableError,
)
from app.chat.agent.tool.types import (
    RetrievalModelResult,
    RetrievalSourceArtifact,
)
from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.projects.models import ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.embeddings import EmbeddingRuntime
from app.rag.retrieval import RetrievalService
from app.rag.retrieval_results import RetrievalResult
from app.statement_index.context import (
    statement_companions_for_retrieval_results,
    statement_metadata_for_retrieval_results,
)
from app.statement_index.queries import StatementIndexQueries


PROJECT_RETRIEVAL_RESULT_LIMIT = 5
DOCUMENT_TEXT_UNAVAILABLE_MESSAGE = (
    "This document has no searchable text yet. Retry after OCR completes."
)
PROJECT_RETRIEVAL_UNAVAILABLE_MESSAGE = (
    "No project documents are searchable yet. Use read_file with a file_path "
    "from document context or ls('/documents/'), or retry after "
    "indexing completes."
)


async def search_project_impl(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    embedding_runtime: EmbeddingRuntime,
    project_id: UUID,
    query: str,
    document_id: str | None = None,
    limit: int = PROJECT_RETRIEVAL_RESULT_LIMIT,
) -> tuple[list[RetrievalModelResult], RetrievalSourceArtifact]:
    """Run project-authorized retrieval and return model JSON plus UI sources."""

    scoped_document_id = None
    async with session_factory() as session:
        if document_id is not None:
            scoped_document_id = await require_project_document(
                session,
                project_id=project_id,
                document_id=document_id,
            )
        await _require_searchable_scope(
            session=session,
            project_id=project_id,
            document_id=scoped_document_id,
        )
        retrieval_results = await RetrievalService(
            session,
            settings=settings,
            embedding_runtime=embedding_runtime,
        ).retrieve(
            query=query,
            project_id=project_id,
            document_id=scoped_document_id,
            limit=limit,
        )
        document_names = await _document_names_for_retrieval_results(
            session=session,
            results=retrieval_results,
        )
        document_titles = {
            document_id: title
            for document_id, (title, _reference) in document_names.items()
        }
        statement_queries = StatementIndexQueries(session)
        statement_contexts = await statement_metadata_for_retrieval_results(
            queries=statement_queries,
            results=retrieval_results,
        )
        companions = await statement_companions_for_retrieval_results(
            queries=statement_queries,
            results=retrieval_results,
        )
        # Statement context enriches retrieved chunks for follow-up lookup; it
        # does not affect ranking, chunk identity, or citation ids.
        citation_refs = retrieval_citation_refs(retrieval_results)
        model_result = [
            retrieval_model_result(
                item,
                document_title=document_names[item.document_id][0],
                document_reference=document_names[item.document_id][1],
                citation_ref=citation_refs[(item.document_id, item.chunk_id)],
                statements=statement_contexts.get(
                    (item.document_id, item.chunk_id),
                    [],
                ),
                companions=companions.get(
                    (item.document_id, item.chunk_id),
                    [],
                ),
            )
            for item in retrieval_results
        ]
        artifact = retrieval_source_artifact(
            retrieval_results,
            document_titles=document_titles,
            citation_refs=citation_refs,
            companions_by_result=companions,
        )
        return model_result, artifact


async def _require_searchable_scope(
    *,
    session: AsyncSession,
    project_id: UUID,
    document_id: UUID | None,
) -> None:
    """Reject only scopes that cannot currently produce a retrieval result."""

    if document_id is None:
        searchable_document_id = await session.scalar(
            select(Document.id)
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .join(DocumentChunk, DocumentChunk.document_id == Document.id)
            .where(
                ProjectDocument.project_id == project_id,
                Document.status == DocumentStatus.indexed,
                DocumentChunk.embedding.is_not(None),
            )
            .limit(1)
        )
        if searchable_document_id is None:
            raise ModelToolUnavailableError(PROJECT_RETRIEVAL_UNAVAILABLE_MESSAGE)
        return

    row = (
        await session.execute(
            select(
                Document.status,
                DocumentArtifact.ocr_markdown,
                DocumentArtifact.source_pdf,
                Document.original_filename,
            )
            .outerjoin(
                DocumentArtifact,
                DocumentArtifact.document_id == Document.id,
            )
            .where(Document.id == document_id)
        )
    ).one()
    status, ocr_markdown, source_pdf, filename = row
    searchable_chunk_id = await session.scalar(
        select(DocumentChunk.id)
        .where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.embedding.is_not(None),
        )
        .limit(1)
    )
    if status == DocumentStatus.indexed and searchable_chunk_id is not None:
        return
    read_call = json.dumps(
        {"file_path": document_virtual_path(document_id)}, ensure_ascii=False
    )
    if isinstance(ocr_markdown, str) and ocr_markdown.strip():
        reason = "This document is not indexed for retrieval yet."
    elif source_pdf:
        reason = "This document has no searchable text."
    else:
        reason = DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
    message = f"{reason} Use read_file with {read_call}."
    if len(message) > MAX_MODEL_TOOL_ERROR_CHARS:
        # Keep long accepted names intact in discovery instead of emitting a
        # truncated locator that the model cannot successfully copy.
        message = (
            f"{reason} Use read_file with the exact file_path "
            "from document context or ls('/documents/')."
        )
    raise ModelToolUnavailableError(message)


async def _document_names_for_retrieval_results(
    *,
    session: AsyncSession,
    results: list[RetrievalResult],
) -> dict[UUID, tuple[str, str]]:
    """Load distinct display titles and stored lookup names for scoped hits."""

    document_ids = list(dict.fromkeys(item.document_id for item in results))
    if not document_ids:
        return {}
    rows = await session.execute(
        select(Document.id, Document.title, Document.original_filename).where(
            Document.id.in_(document_ids)
        )
    )
    return {
        document_id: (title, filename) for document_id, title, filename in rows.all()
    }
