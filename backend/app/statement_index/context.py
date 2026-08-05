"""Build statement-index response payloads from repository records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    CitationPreferredTarget,
    page_indices_from_app_regions,
    preferred_citation_target,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.location_evidence import (
    LocationEvidenceAtom,
    LocationEvidenceSourceKind,
    StatementLocationEvidence,
)
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.schemas import (
    CanonicalStatementSpan,
    StatementIndexRecord,
    StatementSearchRecord,
    StatementSourceSpan,
    statement_page_indices,
    statement_source_span_lines,
    statement_source_span_offsets,
)
from app.statement_index.types import (
    StatementRetrievalMetadataResult,
    StatementSearchResult,
    StatementSearchSourceArtifact,
    statement_markdown_location,
)

if TYPE_CHECKING:
    from app.statement_index.service import StatementIndexService


def statement_display_name(statement: StatementIndexRecord) -> str:
    """Return the canonical display name for an app-visible statement record."""

    return require_statement_display_name_from_parts(
        statement.statement_type,
        statement.author_label,
        statement.system_number,
    )


def preferred_statement_citation_target(
    statement: StatementIndexRecord,
) -> CitationPreferredTarget | None:
    """Choose one tight navigation target without enclosing separated atoms."""

    for target in _part_citation_targets(
        source_kind="statement",
        source_span=statement.source_span,
        evidence=statement.statement_location,
        page_indices=statement_page_indices(statement.page_coverage),
        line_regions=statement.line_regions,
        pdf_regions=statement.pdf_regions,
    ):
        return target
    for target in _part_citation_targets(
        source_kind="proof",
        source_span=statement.proof_source_span,
        evidence=statement.proof_location,
        page_indices=statement_page_indices(statement.proof_page_coverage),
        line_regions=statement.proof_line_regions,
        pdf_regions=statement.proof_pdf_regions,
    ):
        return target
    return None


def _part_citation_targets(
    *,
    source_kind: LocationEvidenceSourceKind,
    source_span: StatementSourceSpan,
    evidence: StatementLocationEvidence | None,
    page_indices: list[int],
    line_regions: Sequence[AppLineRegion],
    pdf_regions: Sequence[AppPdfRegion],
) -> list[CitationPreferredTarget]:
    """Return viable targets from canonical rows and atom-local geometry."""

    targets: list[CitationPreferredTarget] = []
    row_target = preferred_citation_target(
        page_indices=page_indices,
        line_regions=line_regions,
        pdf_regions=pdf_regions,
    )
    if isinstance(source_span, CanonicalStatementSpan) and row_target is not None:
        targets.append(row_target)

    if evidence is None:
        return targets

    atoms = tuple(
        atom
        for atom in evidence.atoms
        if atom.source_kind == source_kind and atom.best_effort_eligible
    )
    ordered_atoms = sorted(atoms, key=lambda atom: 0 if atom.canonical else 1)
    for atom in ordered_atoms:
        target = _atom_citation_target(atom)
        if target is not None and target not in targets:
            targets.append(target)

    return targets


def _atom_citation_target(
    atom: LocationEvidenceAtom,
) -> CitationPreferredTarget | None:
    return preferred_citation_target(
        page_indices=page_indices_from_app_regions(
            atom.line_regions,
            atom.pdf_regions,
        ),
        line_regions=atom.line_regions,
        pdf_regions=atom.pdf_regions,
    )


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


def statement_search_source_artifact(
    record: StatementSearchRecord,
) -> StatementSearchSourceArtifact:
    """Build source highlights paired with a model-facing search result."""

    statement = record.statement
    return {
        "citationId": _statement_citation_id(statement),
        "documentId": str(statement.document_id),
        "title": record.document_title,
        "statementIndex": statement.statement_index,
        "name": statement_display_name(statement),
        "target": preferred_statement_citation_target(statement),
    }
