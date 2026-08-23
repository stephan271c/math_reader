"""Build statement-index response payloads from repository records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID

from app.rag.retrieval_results import RetrievalResult
from app.documents.alignment.resolver import (
    MarkdownGeometrySpan,
    resolve_geometry_for_markdown_spans,
)
from app.documents.regions import (
    CitationPreferredTarget,
    page_indices_from_app_regions,
    preferred_citation_target,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.location_evidence import (
    LocationEvidenceSourceKind,
    StatementLocationEvidence,
)
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.schemas import (
    StatementIndexRecord,
    StatementSearchRecord,
    statement_source_span_lines,
    statement_source_span_offsets,
)
from app.statement_index.types import (
    StatementMarkdownLocation,
    StatementRetrievalMetadataResult,
    StatementSearchResult,
    StatementSearchSourceArtifact,
    statement_markdown_location,
)

if TYPE_CHECKING:
    from app.statement_index.queries import StatementIndexQueries


StatementCompanionPartKind = Literal["statement", "proof"]


@dataclass(frozen=True, slots=True)
class StatementRetrievalCompanion:
    """Canonical missing statement part attached after raw chunk selection."""

    statement_index: int
    name: str
    part_kind: StatementCompanionPartKind
    text: str
    markdown_location: StatementMarkdownLocation
    targets: tuple[CitationPreferredTarget, ...]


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
        evidence=statement.statement_location,
    ):
        return target
    for target in _part_citation_targets(
        source_kind="proof",
        evidence=statement.proof_location,
    ):
        return target
    return None


def _part_citation_targets(
    *,
    source_kind: LocationEvidenceSourceKind,
    evidence: StatementLocationEvidence | None,
) -> list[CitationPreferredTarget]:
    """Return targets from slices owned by navigation-capable locations."""

    if evidence is None:
        return []

    targets: list[CitationPreferredTarget] = []
    for geometry_slice in evidence.geometry_slices:
        location = evidence.text_locations[geometry_slice.text_location_index]
        if location.source_kind != source_kind or not location.navigation:
            continue
        target = preferred_citation_target(
            page_indices=page_indices_from_app_regions(
                geometry_slice.line_regions,
                geometry_slice.pdf_regions,
            ),
            line_regions=geometry_slice.line_regions,
            pdf_regions=geometry_slice.pdf_regions,
        )
        if target is not None and target not in targets:
            targets.append(target)

    return targets


async def statement_metadata_for_retrieval_results(
    *,
    queries: StatementIndexQueries,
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
        statements = await queries.get_retrieval_graph_by_indices(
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
        target_names = await queries.get_display_names_by_indices(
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


async def statement_companions_for_retrieval_results(
    *,
    queries: StatementIndexQueries,
    results: Sequence[RetrievalResult],
) -> dict[tuple[UUID, str], list[StatementRetrievalCompanion]]:
    """Attach missing canonical parts without changing raw retrieval selection.

    A missing part is inferred only from explicit part-level chunk membership.
    Legacy chunks with no membership therefore remain unenriched instead of
    guessing whether a bare statement index represents a statement or proof.
    """

    indices_by_document: dict[UUID, list[int]] = {}
    for item in results:
        indices = indices_by_document.setdefault(item.document_id, [])
        for membership in item.statement_parts:
            if membership.statement_index not in indices:
                indices.append(membership.statement_index)

    statements_by_key: dict[tuple[UUID, int], StatementIndexRecord] = {}
    for document_id, statement_indices in indices_by_document.items():
        if not statement_indices:
            continue
        statements = await queries.get_statements_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )
        statements_by_key.update(
            {
                (document_id, statement.statement_index): statement
                for statement in statements
            }
        )
        missing_indices = [
            statement_index
            for statement_index in statement_indices
            if (document_id, statement_index) not in statements_by_key
        ]
        if missing_indices:
            raise StatementIndexContractError(
                "RetrievalResult statement part membership does not resolve to "
                "app-visible statements for "
                f"document_id={document_id!s}, statement_indices={missing_indices!r}."
            )

    targets_by_part: dict[
        tuple[UUID, int, StatementCompanionPartKind],
        tuple[CitationPreferredTarget, ...],
    ] = {}
    for document_id, statement_indices in indices_by_document.items():
        parts: list[tuple[StatementIndexRecord, StatementCompanionPartKind]] = []
        spans: list[MarkdownGeometrySpan] = []
        for statement_index in statement_indices:
            statement = statements_by_key.get((document_id, statement_index))
            if statement is None:
                continue
            for part_kind, source_span in (
                ("statement", statement.source_span),
                ("proof", statement.proof_source_span),
            ):
                start, end = statement_source_span_offsets(source_span)
                if start is None or end is None:
                    continue
                parts.append((statement, cast(StatementCompanionPartKind, part_kind)))
                spans.append(MarkdownGeometrySpan(start, end))
        geometry = await resolve_geometry_for_markdown_spans(
            document_id,
            spans,
            session=queries.session,
        )
        for (statement, part_kind), resolved in zip(parts, geometry, strict=True):
            target = preferred_citation_target(
                page_indices=page_indices_from_app_regions(
                    resolved.line_regions, resolved.pdf_regions
                ),
                line_regions=resolved.line_regions,
                pdf_regions=resolved.pdf_regions,
            )
            targets_by_part[(document_id, statement.statement_index, part_kind)] = (
                (target,) if target is not None else ()
            )

    output: dict[tuple[UUID, str], list[StatementRetrievalCompanion]] = {}
    for item in results:
        companions: list[StatementRetrievalCompanion] = []
        for membership in sorted(
            item.statement_parts,
            key=lambda value: value.statement_index,
        ):
            statement = statements_by_key.get(
                (item.document_id, membership.statement_index)
            )
            if statement is None:
                continue
            present_parts = frozenset(membership.parts)
            if "statement" in present_parts and "proof" not in present_parts:
                if statement.proof_text is not None:
                    companions.append(
                        _statement_retrieval_companion(
                            statement,
                            part_kind="proof",
                            targets=targets_by_part.get(
                                (item.document_id, statement.statement_index, "proof"),
                                (),
                            ),
                        )
                    )
            elif "proof" in present_parts and "statement" not in present_parts:
                companions.append(
                    _statement_retrieval_companion(
                        statement,
                        part_kind="statement",
                        targets=targets_by_part.get(
                            (item.document_id, statement.statement_index, "statement"),
                            (),
                        ),
                    )
                )
        output[(item.document_id, item.chunk_id)] = companions
    return output


def _statement_retrieval_companion(
    statement: StatementIndexRecord,
    *,
    part_kind: StatementCompanionPartKind,
    targets: tuple[CitationPreferredTarget, ...],
) -> StatementRetrievalCompanion:
    if part_kind == "statement":
        text = statement.statement_text
        source_span = statement.source_span
    else:
        if statement.proof_text is None:
            raise StatementIndexContractError(
                "Proof companion requires canonical proof text for "
                f"statement_index={statement.statement_index}."
            )
        text = statement.proof_text
        source_span = statement.proof_source_span
    start_offset, end_offset = statement_source_span_offsets(source_span)
    start_line, end_line = statement_source_span_lines(source_span)
    return StatementRetrievalCompanion(
        statement_index=statement.statement_index,
        name=statement_display_name(statement),
        part_kind=part_kind,
        text=text,
        markdown_location=statement_markdown_location(
            start_line=start_line,
            end_line=end_line,
            start_offset=start_offset,
            end_offset=end_offset,
        ),
        targets=targets,
    )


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
    *,
    target: CitationPreferredTarget | None,
) -> StatementSearchSourceArtifact:
    """Build source highlights paired with a model-facing search result."""

    statement = record.statement
    return {
        "citationId": _statement_citation_id(statement),
        "documentId": str(statement.document_id),
        "title": record.document_title,
        "statementIndex": statement.statement_index,
        "name": statement_display_name(statement),
        "target": target,
    }
