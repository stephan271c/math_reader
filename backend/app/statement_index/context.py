"""Build statement-index response payloads from repository records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    line_regions_to_payload,
    pdf_regions_to_payload,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.identifier_presentations import (
    statement_name_identifier_presentations,
)
from app.statement_index.location_evidence import (
    StatementLocationEvidence,
    StatementLocationEvidencePayload,
)
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.schemas import (
    StatementIndexRecord,
    StatementSearchRecord,
    statement_page_indices,
    statement_source_span_lines,
    statement_source_span_offsets,
)
from app.statement_index.types import (
    StatementContextResult,
    StatementRelationshipResult,
    StatementRetrievalMetadataResult,
    StatementSearchResult,
    StatementSearchSourceArtifact,
    StatementSearchSourceTarget,
    statement_markdown_location,
)

if TYPE_CHECKING:
    from app.statement_index.service import StatementIndexService

SNIPPET_MAX_CHARS = 320


def _location_payload(
    statement: StatementIndexRecord,
    field_name: str,
) -> StatementLocationEvidencePayload | None:
    evidence: StatementLocationEvidence | None = getattr(statement, field_name, None)
    return evidence.to_payload() if evidence is not None else None


def statement_display_name(statement: StatementIndexRecord) -> str:
    """Return the canonical display name for an app-visible statement record."""

    return require_statement_display_name_from_parts(
        statement.statement_type,
        statement.author_label,
        statement.system_number,
    )


def _snippet(text: str | None) -> str | None:
    if not text:
        return None
    normalized = " ".join(text.split())
    if len(normalized) <= SNIPPET_MAX_CHARS:
        return normalized
    return f"{normalized[: SNIPPET_MAX_CHARS - 3].rstrip()}..."


def _aliases(statement: StatementIndexRecord) -> list[str]:
    aliases: list[str] = []
    for value in (
        statement_display_name(statement),
        statement.author_label,
        statement.system_number,
        *[
            label.get("label")
            for label in statement.labels
            if isinstance(label.get("label"), str)
        ],
    ):
        if isinstance(value, str) and value and value not in aliases:
            aliases.append(value)
    return aliases


def statement_context(
    statement: StatementIndexRecord,
    *,
    document_title: str | None = None,
) -> StatementContextResult:
    """Build the full statement context payload exposed to app callers."""

    display_name = statement_display_name(statement)
    markdown_start_offset, markdown_end_offset = statement_source_span_offsets(
        statement.source_span
    )
    markdown_start_line, markdown_end_line = statement_source_span_lines(
        statement.source_span
    )
    proof_markdown_start_offset, proof_markdown_end_offset = (
        statement_source_span_offsets(statement.proof_source_span)
    )
    proof_markdown_start_line, proof_markdown_end_line = statement_source_span_lines(
        statement.proof_source_span
    )
    payload: StatementContextResult = {
        "document_id": str(statement.document_id),
        "document_title": document_title,
        "statement_index": statement.statement_index,
        "name": display_name,
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "labels": statement.labels,
        "aliases": _aliases(statement),
        "references": statement.references,
        "used_by": statement.used_by,
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        "markdown_start_offset": markdown_start_offset,
        "markdown_end_offset": markdown_end_offset,
        "markdown_start_line": markdown_start_line,
        "markdown_end_line": markdown_end_line,
        "page_indices": statement_page_indices(statement.page_coverage),
        "pdf_regions": pdf_regions_to_payload(statement.pdf_regions),
        "line_regions": line_regions_to_payload(statement.line_regions),
        "statement_location": _location_payload(statement, "statement_location"),
        "proof_markdown_start_offset": proof_markdown_start_offset,
        "proof_markdown_end_offset": proof_markdown_end_offset,
        "proof_markdown_start_line": proof_markdown_start_line,
        "proof_markdown_end_line": proof_markdown_end_line,
        "proof_page_indices": statement_page_indices(statement.proof_page_coverage),
        "proof_pdf_regions": pdf_regions_to_payload(statement.proof_pdf_regions),
        "proof_line_regions": line_regions_to_payload(statement.proof_line_regions),
        "proof_location": _location_payload(statement, "proof_location"),
        "snippet": _snippet(statement.statement_text or statement.proof_text),
    }
    return payload


async def statement_metadata_for_retrieval_results(
    *,
    service: StatementIndexService,
    results: Sequence[RetrievalResult],
) -> dict[tuple[UUID, str], list[StatementRetrievalMetadataResult]]:
    """Attach lean canonical statement graph metadata to retrieval chunks.

    Only statements named by selected chunks and their direct relationship
    endpoints are read. Full statement bodies, labels, and regions stay owned by
    explicit statement lookup.
    """

    indices_by_document: dict[UUID, list[int]] = {}
    for item in results:
        indices = indices_by_document.setdefault(item.document_id, [])
        for statement_index in item.statement_indices:
            if statement_index not in indices:
                indices.append(statement_index)

    cache: dict[tuple[UUID, int], StatementRetrievalMetadataResult] = {}
    for document_id, statement_indices in indices_by_document.items():
        if not statement_indices:
            continue
        statements = await service.get_retrieval_graph_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )
        statements_by_index = {
            statement.statement_index: statement for statement in statements
        }
        for item in results:
            if item.document_id != document_id:
                continue
            for statement_index in item.statement_indices:
                if statement_index not in statements_by_index:
                    raise StatementIndexContractError(
                        "RetrievalResult statement index does not resolve to an "
                        "app-visible statement for "
                        f"document_id={document_id!s}, "
                        f"chunk_id={item.chunk_id!r}, "
                        f"statement_index={statement_index}."
                    )

        statement_names_by_index = {
            statement.statement_index: statement.name for statement in statements
        }
        relationship_target_indices: list[int] = []
        for statement in statements:
            for pointer in (*statement.references, *statement.used_by):
                if (
                    pointer not in statement_names_by_index
                    and pointer not in relationship_target_indices
                ):
                    relationship_target_indices.append(pointer)
        target_names = await service.get_display_names_by_indices(
            document_id=document_id,
            statement_indices=relationship_target_indices,
        )
        statement_names_by_index.update(
            {target.statement_index: target.name for target in target_names}
        )

        for statement in statements:
            cache[(document_id, statement.statement_index)] = {
                "name": statement.name,
                "references": _relationship_names_by_index(
                    statement.references,
                    statement_names_by_index=statement_names_by_index,
                    document_id=statement.document_id,
                    source_statement_index=statement.statement_index,
                    field_name="references",
                ),
                "used_by": _relationship_names_by_index(
                    statement.used_by,
                    statement_names_by_index=statement_names_by_index,
                    document_id=statement.document_id,
                    source_statement_index=statement.statement_index,
                    field_name="used_by",
                ),
            }

    output: dict[tuple[UUID, str], list[StatementRetrievalMetadataResult]] = {}
    for item in results:
        contexts: list[StatementRetrievalMetadataResult] = []
        for statement_index in item.statement_indices:
            key = (item.document_id, statement_index)
            context = cache.get(key)
            if context is not None:
                contexts.append(context)
        output[(item.document_id, item.chunk_id)] = contexts
    return output


def _relationship_names_by_index(
    pointers: Sequence[int],
    *,
    statement_names_by_index: Mapping[int, str],
    document_id: UUID,
    source_statement_index: int,
    field_name: str,
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for pointer in pointers:
        name = statement_names_by_index.get(pointer)
        if not name:
            raise StatementIndexContractError(
                "Statement relationship pointer does not resolve for "
                f"document_id={document_id!s}, "
                f"statement_index={source_statement_index}, "
                f"field={field_name}, target_statement_index={pointer}."
            )
        if name in seen:
            continue
        seen.add(name)
        output.append(name)
    return output


def _statement_citation_id(statement: StatementIndexRecord) -> str:
    return f"{statement.document_id}:statement:{statement.statement_index}"


def _statement_relationship(
    statement: StatementIndexRecord,
) -> StatementRelationshipResult:
    return {
        "document_id": str(statement.document_id),
        "statement_index": statement.statement_index,
        "citation_id": _statement_citation_id(statement),
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
    }


def _relationship_names(statements: list[StatementIndexRecord]) -> list[str]:
    return [statement_display_name(statement) for statement in statements]


def statement_search_model_result(
    record: StatementSearchRecord,
) -> StatementSearchResult:
    """Build the compact model-facing statement search response."""

    statement = record.statement
    markdown_start_offset, markdown_end_offset = statement_source_span_offsets(
        statement.source_span
    )
    markdown_start_line, markdown_end_line = statement_source_span_lines(
        statement.source_span
    )
    proof_markdown_start_offset, proof_markdown_end_offset = (
        statement_source_span_offsets(statement.proof_source_span)
    )
    proof_markdown_start_line, proof_markdown_end_line = statement_source_span_lines(
        statement.proof_source_span
    )
    return {
        "document_id": str(statement.document_id),
        "document_title": record.document_title,
        "name": statement_display_name(statement),
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        "markdown_location": statement_markdown_location(
            start_line=markdown_start_line,
            end_line=markdown_end_line,
            start_offset=markdown_start_offset,
            end_offset=markdown_end_offset,
        ),
        "proof_markdown_location": statement_markdown_location(
            start_line=proof_markdown_start_line,
            end_line=proof_markdown_end_line,
            start_offset=proof_markdown_start_offset,
            end_offset=proof_markdown_end_offset,
        ),
        "equations": statement.equations,
        "references": _relationship_names(record.references),
        "used_by": _relationship_names(record.used_by),
        "name_resolution": {
            "method": record.name_resolution["method"],
            "type_match_method": record.name_resolution["type_match_method"],
            "ambiguous": record.name_resolution["ambiguous"],
            "candidate_count": record.name_resolution["candidate_count"],
        },
    }


def _highlight_target(
    *,
    kind: str,
    label: str,
    page_indices: list[int],
    line_regions: list[AppLineRegion],
    pdf_regions: list[AppPdfRegion],
) -> StatementSearchSourceTarget | None:
    if not page_indices and not line_regions and not pdf_regions:
        return None
    return {
        "kind": kind,
        "label": label,
        "page_indices": page_indices,
        "line_regions": line_regions_to_payload(line_regions),
        "pdf_regions": pdf_regions_to_payload(pdf_regions),
    }


def statement_search_source_artifact(
    record: StatementSearchRecord,
    *,
    tool_call_id: str | None,
) -> StatementSearchSourceArtifact:
    """Build source highlights paired with a model-facing search result."""

    statement = record.statement
    identifier_presentations = statement_name_identifier_presentations(
        labels=statement.labels,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
    )
    targets = [
        target
        for target in (
            _highlight_target(
                kind="statement",
                label="Highlight statement",
                page_indices=statement_page_indices(statement.page_coverage),
                line_regions=statement.line_regions,
                pdf_regions=statement.pdf_regions,
            ),
            _highlight_target(
                kind="proof",
                label="Highlight proof",
                page_indices=statement_page_indices(statement.proof_page_coverage),
                line_regions=statement.proof_line_regions,
                pdf_regions=statement.proof_pdf_regions,
            ),
        )
        if target is not None
    ]
    return {
        "toolCallId": tool_call_id,
        "document_id": str(statement.document_id),
        "document_title": record.document_title,
        "statement_index": statement.statement_index,
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "identifiers": [
            presentation.to_payload() for presentation in identifier_presentations
        ],
        "aliases": _aliases(statement),
        "targets": targets,
    }


def statement_search_result(record: StatementSearchRecord) -> dict[str, Any]:
    """Build the detailed statement search response for app/UI callers."""

    statement = record.statement
    markdown_start_offset, markdown_end_offset = statement_source_span_offsets(
        statement.source_span
    )
    markdown_start_line, markdown_end_line = statement_source_span_lines(
        statement.source_span
    )
    proof_markdown_start_offset, proof_markdown_end_offset = (
        statement_source_span_offsets(statement.proof_source_span)
    )
    proof_markdown_start_line, proof_markdown_end_line = statement_source_span_lines(
        statement.proof_source_span
    )
    page_indices = statement_page_indices(statement.page_coverage)
    proof_page_indices = statement_page_indices(statement.proof_page_coverage)
    return {
        "document_id": str(statement.document_id),
        "document_title": record.document_title,
        "statement_id": str(statement.id),
        "statement_index": statement.statement_index,
        "citation_id": _statement_citation_id(statement),
        "name": statement_display_name(statement),
        "statement_type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "labels": statement.labels,
        "aliases": _aliases(statement),
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        "markdown_start_offset": markdown_start_offset,
        "markdown_end_offset": markdown_end_offset,
        "markdown_start_line": markdown_start_line,
        "markdown_end_line": markdown_end_line,
        "page_start_index": (
            statement.page_coverage.start_index
            if statement.page_coverage is not None
            else None
        ),
        "page_end_index": (
            statement.page_coverage.end_index
            if statement.page_coverage is not None
            else None
        ),
        "page_indices": page_indices,
        "pdf_regions": pdf_regions_to_payload(statement.pdf_regions),
        "line_regions": line_regions_to_payload(statement.line_regions),
        "proof_markdown_start_offset": proof_markdown_start_offset,
        "proof_markdown_end_offset": proof_markdown_end_offset,
        "proof_markdown_start_line": proof_markdown_start_line,
        "proof_markdown_end_line": proof_markdown_end_line,
        "proof_page_start_index": (
            statement.proof_page_coverage.start_index
            if statement.proof_page_coverage is not None
            else None
        ),
        "proof_page_end_index": (
            statement.proof_page_coverage.end_index
            if statement.proof_page_coverage is not None
            else None
        ),
        "proof_page_indices": proof_page_indices,
        "proof_pdf_regions": pdf_regions_to_payload(statement.proof_pdf_regions),
        "proof_line_regions": line_regions_to_payload(statement.proof_line_regions),
        "equations": statement.equations,
        "references": [
            _statement_relationship(reference) for reference in record.references
        ],
        "used_by": [_statement_relationship(source) for source in record.used_by],
        "name_resolution": record.name_resolution,
    }
