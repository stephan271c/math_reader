"""Named-statement search policy over the statement query boundary."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import re
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from doc_processing.text_spans import half_open_span_line_numbers, line_start_offsets

from app.statement_index.context import (
    statement_search_model_result,
    statement_search_source_artifact,
)
from app.documents.alignment.resolver import (
    MarkdownGeometrySpan,
    resolve_geometry_for_markdown_spans,
)
from app.documents.alignment.reader import AlignmentUnavailableError
from app.documents.regions import (
    page_indices_from_app_regions,
    preferred_citation_target,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.names import statement_display_name_from_parts
from app.statement_index.normalization import normalize_statement_label_variants
from app.statement_index.resolution import (
    ParsedStatementName,
    resolve_statement_name,
    statement_name_identifiers,
    statement_name_registry_entry,
)
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.schemas import (
    StatementIndexRecord,
    StatementSearchRecord,
    statement_source_span_offsets,
)
from app.statement_index.types import (
    StatementSearchResult,
    StatementSearchSourcesArtifact,
)

_STATEMENT_NAME_RE = re.compile(r"^\s*([A-Za-z]+)\.?\s+(.+?)\s*$")
_PARENT_SUBITEM_RE = re.compile(
    r"^(.*?)(?:\.?\(\s*(?:\d+|[A-Za-z]|[IVXLCDM]+)\s*\))\.?$",
    re.IGNORECASE,
)
_FALLBACK_METHODS = frozenset(
    {
        "type_typo",
        "unique_label_fallback",
        "parent_label_fallback",
        "duplicate_fallback",
    }
)
logger = logging.getLogger(__name__)


class StatementNameSearch:
    """Resolve document-local statement names and assemble search responses."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.queries = StatementIndexQueries(session)

    async def search_document_statement(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> StatementSearchResult:
        """Search by normalized exact-label lookup and return the model shape."""

        records = await self._search_document_statement_records(
            document_id=document_id,
            query=query,
        )
        return {
            "matches": [statement_search_model_result(record) for record in records]
        }

    async def search_document_statement_with_source(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> tuple[StatementSearchResult, StatementSearchSourcesArtifact]:
        """Search by name and return both model payload and source artifact."""

        records = await self._search_document_statement_records(
            document_id=document_id,
            query=query,
        )
        artifacts = []
        for rank, record in enumerate(records, start=1):
            start, end = statement_source_span_offsets(record.statement.source_span)
            spans = (
                [MarkdownGeometrySpan(start, end)]
                if start is not None and end is not None
                else []
            )
            try:
                geometry = await resolve_geometry_for_markdown_spans(
                    document_id,
                    spans,
                    session=self.session,
                )
            except AlignmentUnavailableError:
                geometry = ()
            target = next(
                (
                    preferred_citation_target(
                        page_indices=page_indices_from_app_regions(
                            item.line_regions, item.pdf_regions
                        ),
                        line_regions=item.line_regions,
                        pdf_regions=item.pdf_regions,
                    )
                    for item in geometry
                    if item.line_regions or item.pdf_regions
                ),
                None,
            )
            artifacts.append(
                statement_search_source_artifact(
                    record,
                    rank=rank,
                    target=target,
                )
            )
        return (
            {"matches": [statement_search_model_result(record) for record in records]},
            {"sources": artifacts},
        )

    async def _search_document_statement_records(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> tuple[StatementSearchRecord, ...]:
        parsed_name = _parse_statement_name_query(query)
        if parsed_name is None:
            return ()

        normalized_labels = tuple(
            item.value
            for item in normalize_statement_label_variants(
                parsed_name.raw_label,
                parent_label=parsed_name.parent_label,
            )
        )
        matches = await self.queries.find_by_labels(
            document_id=document_id,
            labels=normalized_labels,
        )
        if not matches:
            return ()
        registry = tuple(
            statement_name_registry_entry(
                target=candidate,
                statement_index=candidate.statement_index,
                statement_type=candidate.statement_type,
                display_name=statement_display_name_from_parts(
                    candidate.statement_type,
                    candidate.author_label,
                    candidate.system_number,
                ),
                identifiers=statement_name_identifiers(tuple(candidate.labels)),
            )
            for candidate in matches
        )
        resolution = resolve_statement_name(parsed_name, registry)
        if resolution is None:
            return ()
        resolution_metadata = resolution.to_metadata()
        _log_resolution_fallback(resolution_metadata, consumer="search")

        matches_by_index = {
            candidate.statement_index: candidate for candidate in matches
        }
        statements = tuple(
            matches_by_index[statement_index]
            for statement_index in resolution.ranked_candidate_indices[:5]
        )
        target_indices = list(
            dict.fromkeys(
                pointer
                for statement in statements
                for pointer in (*statement.references, *statement.used_by)
            )
        )
        relationship_records = await self.queries.get_statements_by_indices(
            document_id=document_id,
            statement_indices=target_indices,
        )
        by_key = {
            (record.document_id, record.statement_index): record
            for record in relationship_records
        }
        document_source = await self.queries.get_document_read_source(
            document_id=document_id
        )
        if document_source is None:
            raise StatementIndexContractError(
                "Matched statement document title does not resolve for "
                f"document_id={document_id!s}, "
                f"statement_index={statements[0].statement_index}."
            )
        document_title, document_reference, markdown = document_source
        line_starts = line_start_offsets(markdown) if markdown is not None else ()
        return tuple(
            StatementSearchRecord(
                document_title=document_title,
                document_reference=document_reference,
                markdown_start_line=(
                    half_open_span_line_numbers(
                        line_starts,
                        start=statement.source_span.start_offset,
                        end=statement.source_span.end_offset,
                    )[0]
                    if markdown is not None
                    and statement.source_span.end_offset <= len(markdown)
                    else None
                ),
                statement=statement,
                references=_resolved_relationship_records(
                    statement=statement,
                    field_name="references",
                    pointers=statement.references,
                    by_key=by_key,
                ),
                used_by=_resolved_relationship_records(
                    statement=statement,
                    field_name="used_by",
                    pointers=statement.used_by,
                    by_key=by_key,
                ),
                name_resolution=resolution_metadata,
            )
            for statement in statements
        )


def _parse_statement_name_query(query: str) -> ParsedStatementName | None:
    """Parse a tool query without performing registry-independent type repair."""

    match = _STATEMENT_NAME_RE.match(query)
    if match is None:
        return None
    raw_label = match.group(2)
    if not normalize_statement_label_variants(raw_label):
        return None
    parent_match = _PARENT_SUBITEM_RE.match(raw_label)
    return ParsedStatementName(
        raw_type=match.group(1),
        raw_label=raw_label,
        parent_label=parent_match.group(1) if parent_match else None,
        raw_name=query.strip(),
    )


def _log_resolution_fallback(
    metadata: dict[str, Any],
    *,
    consumer: str,
) -> None:
    if metadata["method"] not in _FALLBACK_METHODS:
        return
    logger.info(
        "statement_name_resolution_fallback",
        extra={
            "statement_name_consumer": consumer,
            "statement_name_resolution": metadata,
        },
    )


def _resolved_relationship_records(
    *,
    statement: StatementIndexRecord,
    field_name: str,
    pointers: Sequence[int],
    by_key: dict[tuple[UUID, int], StatementIndexRecord],
) -> list[StatementIndexRecord]:
    records: list[StatementIndexRecord] = []
    for pointer in pointers:
        target = by_key.get((statement.document_id, pointer))
        if target is None:
            raise StatementIndexContractError(
                "Statement relationship pointer does not resolve for "
                f"document_id={statement.document_id!s}, "
                f"statement_index={statement.statement_index}, "
                f"field={field_name}, target_statement_index={pointer}."
            )
        records.append(target)
    return records
