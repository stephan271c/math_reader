from __future__ import annotations

from uuid import UUID

from app.chat.agent.tool.types import (
    RetrievalArtifactSource,
    RetrievalModelResult,
    RetrievalModelStatementContextResult,
    RetrievalSourceArtifact,
)
from app.rag.retrieval import RetrievalResult
from app.region_geometry import line_regions_to_payload, pdf_regions_to_payload
from app.statement_index.types import StatementContextResult

RETRIEVAL_SNIPPET_MAX_CHARS = 320


def _citation_id(document_id: str, chunk_id: str) -> str:
    return f"{document_id}:chunk:{chunk_id}"


def retrieval_model_result(
    item: RetrievalResult,
    *,
    document_title: str,
    statements: list[StatementContextResult] | None = None,
) -> RetrievalModelResult:
    document_id = str(item.document_id)
    return {
        "document_id": document_id,
        "document_title": document_title,
        "chunk_id": item.chunk_id,
        "citation_id": _citation_id(document_id, item.chunk_id),
        "score": item.score,
        "text": item.text,
        "markdown_location": {
            "start_line": item.markdown_start_line,
            "end_line": item.markdown_end_line,
            "start_offset": item.markdown_start_offset,
            "end_offset": item.markdown_end_offset,
        },
        "statements": [
            retrieval_model_statement_context(statement)
            for statement in (statements or [])
        ],
    }


def retrieval_model_statement_context(
    statement: StatementContextResult,
) -> RetrievalModelStatementContextResult:
    return {
        "name": statement["name"],
        "statement_type": statement["statement_type"],
        "author_label": statement["author_label"],
        "system_number": statement["system_number"],
        "statement": statement["statement"],
        "proof": statement["proof"],
        "reference_names": statement.get("reference_names", []),
        "used_by_names": statement.get("used_by_names", []),
        "markdown_location": {
            "start_line": statement["markdown_start_line"],
            "end_line": statement["markdown_end_line"],
        },
        "proof_markdown_location": {
            "start_line": statement["proof_markdown_start_line"],
            "end_line": statement["proof_markdown_end_line"],
            "start_offset": statement["proof_markdown_start_offset"],
            "end_offset": statement["proof_markdown_end_offset"],
        },
    }


def retrieval_source_artifact(
    results: list[RetrievalResult],
    *,
    document_titles: dict[UUID, str],
    tool_call_id: str | None,
) -> RetrievalSourceArtifact:
    return {
        "toolCallId": tool_call_id,
        "sources": [
            retrieval_artifact_source(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
            )
            for item in results
        ],
    }


def retrieval_artifact_source(
    item: RetrievalResult,
    *,
    document_title: str,
) -> RetrievalArtifactSource:
    document_id = str(item.document_id)
    citation_id = _citation_id(document_id, item.chunk_id)
    return {
        "sourceId": citation_id,
        "documentId": document_id,
        "documentTitle": document_title,
        "chunkId": item.chunk_id,
        "citationId": citation_id,
        "title": document_title,
        "pageIndices": item.page_indices,
        "markdownStartLine": item.markdown_start_line,
        "markdownEndLine": item.markdown_end_line,
        "line_regions": line_regions_to_payload(item.line_regions),
        "pdf_regions": pdf_regions_to_payload(item.pdf_regions),
        "snippet": _retrieval_snippet(item.text),
    }


def _retrieval_snippet(text: str | None) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= RETRIEVAL_SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: RETRIEVAL_SNIPPET_MAX_CHARS - 3].rstrip()}..."
