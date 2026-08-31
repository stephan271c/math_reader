"""Build model content and UI source artifacts for retrieval tools.

Model JSON stays compact for reasoning. Artifacts preserve client-facing source
fields and region payloads used to highlight citations in document viewers.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from uuid import UUID

from app.chat.agent.tool.types import (
    RetrievalArtifactCompanionTarget,
    RetrievalArtifactSource,
    RetrievalModelCompanionResult,
    RetrievalModelResult,
    RetrievalModelStatementContextResult,
    RetrievalSourceArtifact,
)
from app.chat.assistant_payloads import RAG_SOURCE_PREVIEW_MAX_CHARS
from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import preferred_citation_target
from app.statement_index.types import StatementRetrievalMetadataResult
from app.statement_index.context import StatementRetrievalCompanion

RETRIEVAL_SNIPPET_MAX_CHARS = RAG_SOURCE_PREVIEW_MAX_CHARS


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
    statements: list[StatementRetrievalMetadataResult],
    companions: list[StatementRetrievalCompanion],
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
        "companions": [
            retrieval_model_companion(companion) for companion in companions
        ],
    }


def retrieval_model_statement_context(
    statement: StatementRetrievalMetadataResult,
) -> RetrievalModelStatementContextResult:
    """Expose names and direct graph links as statement-search follow-up keys."""

    return {
        "name": statement["name"],
        "statement_text": statement["statement_text"],
        "references": statement["references"],
        "used_by": statement["used_by"],
    }


def retrieval_model_companion(
    companion: StatementRetrievalCompanion,
) -> RetrievalModelCompanionResult:
    """Expose canonical companion text and its independent Markdown span."""

    return {
        "statement_index": companion.statement_index,
        "name": companion.name,
        "part_kind": companion.part_kind,
        "text": companion.text,
        "markdown_location": companion.markdown_location,
    }


def retrieval_source_artifact(
    results: list[RetrievalResult],
    *,
    document_titles: dict[UUID, str],
    citation_refs: dict[tuple[UUID, str], RetrievalCitationRef],
    companions_by_result: dict[tuple[UUID, str], list[StatementRetrievalCompanion]]
    | None = None,
    max_sources: int | None = None,
    max_serialized_bytes: int | None = None,
) -> RetrievalSourceArtifact:
    """Build the non-prose source payload consumed by chat clients."""

    sources = [
        retrieval_artifact_source(
            item,
            document_title=document_titles.get(item.document_id, "Untitled"),
            citation_ref=citation_refs[(item.document_id, item.chunk_id)],
            companions=(companions_by_result or {}).get(
                (item.document_id, item.chunk_id),
                [],
            ),
        )
        for item in results
    ]
    if max_sources is not None:
        sources = sources[:max_sources]
    if max_serialized_bytes is not None:
        sources = _sources_within_serialized_budget(
            sources,
            max_serialized_bytes=max_serialized_bytes,
        )
    return {"sources": sources}


def retrieval_artifact_source(
    item: RetrievalResult,
    *,
    document_title: str,
    citation_ref: RetrievalCitationRef,
    companions: list[StatementRetrievalCompanion] | None = None,
) -> RetrievalArtifactSource:
    """Convert one retrieval hit into a client highlight source."""

    document_id = str(item.document_id)
    return {
        "citationId": _citation_id(document_id, item.chunk_id),
        "sourceRef": citation_ref.source_ref,
        "documentId": document_id,
        "title": document_title,
        "chunkId": item.chunk_id,
        "target": preferred_citation_target(
            page_indices=item.page_indices,
            line_regions=item.line_regions,
            pdf_regions=item.pdf_regions,
        ),
        "companions": [
            target
            for companion in companions or []
            for target in retrieval_artifact_companion_targets(companion)
        ],
        "snippet": _retrieval_snippet(item.text),
    }


def retrieval_artifact_companion_targets(
    companion: StatementRetrievalCompanion,
) -> list[RetrievalArtifactCompanionTarget]:
    """Keep disconnected geometry as distinct targets under one source marker."""

    targets = companion.targets or (None,)
    return [
        {
            "statementIndex": companion.statement_index,
            "name": companion.name,
            "partKind": companion.part_kind,
            "target": target,
        }
        for target in targets
    ]


def _sources_within_serialized_budget(
    sources: list[RetrievalArtifactSource],
    *,
    max_serialized_bytes: int,
) -> list[RetrievalArtifactSource]:
    """Retain ordered sources while conservatively bounding artifact JSON bytes."""

    if max_serialized_bytes < _serialized_artifact_size([]):
        raise ValueError("Artifact byte budget cannot encode an empty source list.")

    retained: list[RetrievalArtifactSource] = []
    for source in sources:
        candidate = [*retained, source]
        if _serialized_artifact_size(candidate) <= max_serialized_bytes:
            retained.append(source)
    return retained


def _serialized_artifact_size(sources: list[RetrievalArtifactSource]) -> int:
    return len(
        json.dumps(
            {"sources": sources},
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _retrieval_snippet(text: str) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= RETRIEVAL_SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: RETRIEVAL_SNIPPET_MAX_CHARS - 3].rstrip()}..."
