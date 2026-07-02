"""Build model content and UI source artifacts for retrieval tools.

Model JSON stays compact for reasoning. Artifacts preserve client-facing source
fields and region payloads used to highlight citations in document viewers.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from app.chat.agent.tool.types import (
    RetrievalArtifactSource,
    RetrievalModelResult,
    RetrievalModelStatementContextResult,
    RetrievalSourceArtifact,
)
from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import line_regions_to_payload, pdf_regions_to_payload
from app.statement_index.types import StatementContextResult

RETRIEVAL_SNIPPET_MAX_CHARS = 320


@dataclass(frozen=True, slots=True)
class RetrievalCitationRef:
    """Compact refs the model can cite without repeating document UUIDs."""

    document_ref: str
    source_ref: str


def _citation_id(document_id: str, chunk_id: str) -> str:
    """Return the stable join key shared by model results and artifacts."""

    return f"{document_id}:chunk:{chunk_id}"


def retrieval_citation_refs(
    results: list[RetrievalResult],
) -> dict[tuple[UUID, str], RetrievalCitationRef]:
    """Assign compact refs while keeping chunk ids unambiguous across documents."""

    document_ids = list(dict.fromkeys(item.document_id for item in results))
    document_refs = {
        document_id: f"D{index}"
        for index, document_id in enumerate(document_ids, start=1)
    }
    needs_document_ref = len(document_ids) > 1
    return {
        (item.document_id, item.chunk_id): RetrievalCitationRef(
            document_ref=document_refs[item.document_id],
            source_ref=(
                f"{document_refs[item.document_id]}:{item.chunk_id}"
                if needs_document_ref
                else item.chunk_id
            ),
        )
        for item in results
    }


def retrieval_model_result(
    item: RetrievalResult,
    *,
    document_title: str,
    citation_ref: RetrievalCitationRef,
    statements: list[StatementContextResult],
) -> RetrievalModelResult:
    """Serialize one retrieval hit for model consumption."""

    document_id = str(item.document_id)
    return {
        "document_id": document_id,
        "document_title": document_title,
        "document_ref": citation_ref.document_ref,
        "chunk_id": item.chunk_id,
        "source_ref": citation_ref.source_ref,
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
            retrieval_model_statement_context(statement) for statement in statements
        ],
    }


def retrieval_model_statement_context(
    statement: StatementContextResult,
) -> RetrievalModelStatementContextResult:
    """Expose statement context without the full UI highlight payload."""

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
    citation_refs: dict[tuple[UUID, str], RetrievalCitationRef],
    tool_call_id: str | None,
) -> RetrievalSourceArtifact:
    """Build the non-prose source payload consumed by chat clients."""

    return {
        "toolCallId": tool_call_id,
        "sources": [
            retrieval_artifact_source(
                item,
                document_title=document_titles.get(item.document_id, "Untitled"),
                citation_ref=citation_refs[(item.document_id, item.chunk_id)],
            )
            for item in results
        ],
    }


def retrieval_artifact_source(
    item: RetrievalResult,
    *,
    document_title: str,
    citation_ref: RetrievalCitationRef,
) -> RetrievalArtifactSource:
    """Convert one retrieval hit into a client highlight source."""

    document_id = str(item.document_id)
    citation_id = _citation_id(document_id, item.chunk_id)
    return {
        "sourceId": citation_id,
        "sourceRef": citation_ref.source_ref,
        "documentId": document_id,
        "documentRef": citation_ref.document_ref,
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


def _retrieval_snippet(text: str) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= RETRIEVAL_SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: RETRIEVAL_SNIPPET_MAX_CHARS - 3].rstrip()}..."
