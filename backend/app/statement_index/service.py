"""Service API for statement-index ingestion, lookup, and search responses."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import re
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.context import (
    statement_search_model_result,
    statement_search_result,
    statement_search_source_artifact,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.normalization import normalize_statement_label_variants
from app.statement_index.resolution import (
    ParsedStatementName,
    resolve_statement_name,
    statement_name_identifiers,
    statement_name_registry_entry,
)
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
    serialize_statement_index_records,
)
from app.statement_index.schemas import (
    StatementCatalogRecord,
    StatementDisplayNameRecord,
    StatementIndexRecord,
    StatementRetrievalGraphRecord,
    StatementSearchRecord,
)
from app.statement_index.types import (
    StatementSearchResult,
    StatementSearchSourceArtifact,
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


class StatementIndexService:
    """App service that exposes serialized statement-index records and responses."""

    def __init__(self, session: AsyncSession) -> None:
        self.repository = StatementIndexRepository(session)

    async def get_statement(
        self,
        *,
        document_id: UUID,
        statement_index: int,
    ) -> StatementIndexRecord | None:
        statement = await self.repository.get_statement(
            document_id=document_id,
            statement_index=statement_index,
        )
        if statement is None:
            return None
        return serialize_statement_index_record(statement)

    async def list_catalog_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementCatalogRecord]:
        return await self.repository.list_catalog_by_document(document_id=document_id)

    async def get_retrieval_graph_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementRetrievalGraphRecord]:
        return await self.repository.list_retrieval_graph_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )

    async def get_display_names_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementDisplayNameRecord]:
        return await self.repository.list_display_names_by_indices(
            document_id=document_id,
            statement_indices=statement_indices,
        )

    async def get_statements_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementIndexRecord]:
        """Return found statements in caller-requested index order."""

        requested_indices = list(dict.fromkeys(statement_indices))
        if not requested_indices:
            return []
        statements = await self.repository.list_by_indices(
            document_id=document_id,
            statement_indices=requested_indices,
        )
        records = serialize_statement_index_records(statements)
        serialized_by_index = {record.statement_index: record for record in records}
        return [
            serialized_by_index[index]
            for index in requested_indices
            if index in serialized_by_index
        ]

    async def find_by_label(
        self,
        *,
        document_id: UUID,
        statement_type: str,
        label: str,
    ) -> list[StatementIndexRecord]:
        statements = await self.repository.find_by_label(
            document_id=document_id,
            statement_type=statement_type,
            label=label,
        )
        if not statements:
            return []
        return serialize_statement_index_records(statements)

    async def find_overlapping_offsets(
        self,
        *,
        document_id: UUID,
        start: int,
        end: int,
    ) -> list[StatementIndexRecord]:
        statements = await self.repository.find_overlapping_offsets(
            document_id=document_id,
            start=start,
            end=end,
        )
        if not statements:
            return []
        return serialize_statement_index_records(statements)

    async def list_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementIndexRecord]:
        statements = await self.repository.list_all_by_document(document_id=document_id)
        if not statements:
            return []
        return serialize_statement_index_records(statements)

    async def search_document_statement(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> StatementSearchResult | None:
        """Search by normalized exact-label lookup and return the model shape."""

        record = await self._search_document_statement_record(
            document_id=document_id,
            query=query,
        )
        if record is None:
            return None
        return statement_search_model_result(record)

    async def search_document_statement_with_source(
        self,
        *,
        document_id: UUID,
        query: str,
        tool_call_id: str | None = None,
    ) -> tuple[StatementSearchResult, StatementSearchSourceArtifact] | None:
        """Search by name and return both model payload and source artifact."""

        record = await self._search_document_statement_record(
            document_id=document_id,
            query=query,
        )
        if record is None:
            return None
        return (
            statement_search_model_result(record),
            statement_search_source_artifact(record, tool_call_id=tool_call_id),
        )

    async def search_document_statement_detail(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> dict[str, Any] | None:
        """Search by name and return the detailed app/UI response shape."""

        record = await self._search_document_statement_record(
            document_id=document_id,
            query=query,
        )
        if record is None:
            return None
        return statement_search_result(record)

    async def _search_document_statement_record(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> StatementSearchRecord | None:
        parsed_name = _parse_statement_name_query(query)
        if parsed_name is None:
            return None

        normalized_labels = tuple(
            item.value
            for item in normalize_statement_label_variants(
                parsed_name.raw_label,
                parent_label=parsed_name.parent_label,
            )
        )
        matches = await self.repository.find_by_labels(
            document_id=document_id,
            labels=normalized_labels,
        )
        if not matches:
            return None
        registry = tuple(
            statement_name_registry_entry(
                target=candidate,
                statement_index=candidate.statement_index,
                statement_type=candidate.statement_type,
                display_name=require_statement_display_name_from_parts(
                    candidate.statement_type,
                    candidate.author_label,
                    candidate.system_number,
                ),
                author_label=candidate.author_label,
                system_number=candidate.system_number,
                identifiers=statement_name_identifiers(
                    tuple(
                        {
                            "kind": label.label_kind,
                            "type": label.normalized_type,
                            "label": label.normalized_label,
                        }
                        for label in candidate.labels
                    )
                ),
            )
            for candidate in matches
        )
        resolution = resolve_statement_name(parsed_name, registry)
        if resolution is None:
            return None
        _log_resolution_fallback(resolution.to_metadata(), consumer="search")

        matched = resolution.target
        statement = serialize_statement_index_record(matched)
        target_indices = list(
            dict.fromkeys((*statement.references, *statement.used_by))
        )
        relationship_statements = await self.repository.list_by_indices(
            document_id=document_id,
            statement_indices=target_indices,
        )
        relationship_records = serialize_statement_index_records(
            relationship_statements
        )
        by_key = {
            (record.document_id, record.statement_index): record
            for record in relationship_records
        }
        document_title = await self.repository.get_document_title(
            document_id=document_id
        )
        if document_title is None:
            raise StatementIndexContractError(
                "Matched statement document title does not resolve for "
                f"document_id={document_id!s}, "
                f"statement_index={statement.statement_index}."
            )
        return StatementSearchRecord(
            document_title=document_title,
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
            name_resolution=resolution.to_metadata(),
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
