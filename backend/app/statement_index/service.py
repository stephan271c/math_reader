from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.context import (
    statement_search_model_result,
    statement_search_result,
    statement_search_source_artifact,
)
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
    serialize_statement_index_records,
)
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    StatementCatalogRecord,
    StatementIndexRecord,
    StatementSearchRecord,
)
from app.statement_index.types import (
    StatementSearchResult,
    StatementSearchSourceArtifact,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.statements.types import TYPE_ALIASES

_STATEMENT_NAME_RE = re.compile(r"^\s*([A-Za-z]+)\.?\s+(.+?)\s*$")


class StatementIndexService:
    def __init__(self, session: AsyncSession) -> None:
        self.repository = StatementIndexRepository(session)

    async def replace_for_document(
        self,
        *,
        document_id: UUID,
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str | None = None,
    ) -> None:
        await self.repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=ocr_markdown,
        )

    async def delete_for_document(self, *, document_id: UUID) -> None:
        await self.repository.delete_for_document(document_id=document_id)

    async def get_statement(
        self,
        *,
        document_id: UUID,
        statement_index: int,
    ) -> StatementIndexRecord | None:
        return await self.get_statement_detail(
            document_id=document_id,
            statement_index=statement_index,
        )

    async def get_statement_detail(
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

    async def get_statements_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementIndexRecord]:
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

    async def list_statement_details_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementIndexRecord]:
        statements = await self.repository.list_all_by_document(document_id=document_id)
        if not statements:
            return []
        return serialize_statement_index_records(statements)

    async def list_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementIndexRecord]:
        return await self.list_statement_details_by_document(document_id=document_id)

    async def search_document_statement(
        self,
        *,
        document_id: UUID,
        query: str,
    ) -> StatementSearchResult | None:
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
        named_query = _parse_statement_name_query(query)
        if named_query is None:
            return None

        records = await self.repository.list_document_statement_records(
            document_id=document_id,
        )
        if not records:
            return None

        matched_record = next(
            (
                record
                for record in records
                if _is_exact_label_match(record.statement, named_query)
            ),
            None,
        )
        if matched_record is None:
            return None
        relationship_records = _relationship_records(
            [matched_record],
            records,
        )
        statement = matched_record.statement
        return StatementSearchRecord(
            document_title=matched_record.document_title,
            statement=statement,
            references=relationship_records.get(
                (
                    statement.document_id,
                    "references",
                    statement.statement_index,
                ),
                [],
            ),
            used_by=relationship_records.get(
                (
                    statement.document_id,
                    "used_by",
                    statement.statement_index,
                ),
                [],
            ),
            match_score=100.0,
            matched_fields=["label"],
        )

    async def get_resolved_payload(self, *, document_id: UUID) -> dict[str, Any]:
        return {
            "statements": await self.repository.list_payload_statements(
                document_id=document_id
            )
        }


def _parse_statement_name_query(query: str) -> tuple[str, tuple[str, ...]] | None:
    match = _STATEMENT_NAME_RE.match(query)
    if match is None:
        return None
    normalized_type = _normalize_statement_type_with_typos(match.group(1))
    normalized_labels = _normalize_statement_label_candidates(match.group(2))
    if not normalized_type or not normalized_labels:
        return None
    return normalized_type, normalized_labels


def _normalize_statement_label_candidates(raw_label: str) -> tuple[str, ...]:
    normalized_label = normalize_label_canonical(raw_label)
    if not normalized_label:
        return ()
    candidates = [normalized_label]
    stripped_label = normalized_label.rstrip(".")
    if stripped_label and stripped_label != normalized_label:
        candidates.append(stripped_label)
    return tuple(candidates)


def _normalize_statement_type_with_typos(raw_type: str) -> str | None:
    normalized_type = normalize_type(raw_type)
    if normalized_type is not None:
        return normalized_type

    normalized_candidate = " ".join(raw_type.lower().split())
    if not normalized_candidate:
        return None
    for alias in TYPE_ALIASES:
        if _statement_type_matches(normalized_candidate, alias):
            return normalize_type(alias)
    return None


def _statement_type_matches(candidate: str, expected: str) -> bool:
    if not candidate or candidate[0] != expected[0]:
        return False
    compact_candidate = re.sub(r"\s+", "", candidate)
    compact_expected = re.sub(r"\s+", "", expected)
    max_distance = 1 if len(compact_expected) <= 7 else 2
    return _edit_distance_at_most(compact_candidate, compact_expected, max_distance)


def _edit_distance_at_most(left: str, right: str, max_distance: int) -> bool:
    if abs(len(left) - len(right)) > max_distance:
        return False
    if left == right:
        return True

    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        row_minimum = current[0]
        for right_index, right_char in enumerate(right, start=1):
            cost = 0 if left_char == right_char else 1
            value = min(
                previous[right_index] + 1,
                current[right_index - 1] + 1,
                previous[right_index - 1] + cost,
            )
            current.append(value)
            row_minimum = min(row_minimum, value)
        if row_minimum > max_distance:
            return False
        previous = current
    return previous[len(right)] <= max_distance


def _is_exact_label_match(
    statement: StatementIndexRecord,
    named_query: tuple[str, tuple[str, ...]] | None,
) -> bool:
    if named_query is None:
        return False
    normalized_type, normalized_labels = named_query
    for label in statement.labels:
        if (
            label.get("type") == normalized_type
            and label.get("label") in normalized_labels
        ):
            return True
    return False


def _relationship_records(
    selected: list[DocumentStatementIndexRecord],
    all_records: list[DocumentStatementIndexRecord],
) -> dict[tuple[UUID, str, int], list[StatementIndexRecord]]:
    by_key = {
        (
            record.statement.document_id,
            record.statement.statement_index,
        ): record.statement
        for record in all_records
    }
    output: dict[tuple[UUID, str, int], list[StatementIndexRecord]] = {}
    for record in selected:
        statement = record.statement
        output[(statement.document_id, "references", statement.statement_index)] = [
            target
            for pointer in statement.references
            if (target := by_key.get((statement.document_id, pointer))) is not None
        ]
        output[(statement.document_id, "used_by", statement.statement_index)] = [
            source
            for pointer in statement.used_by
            if (source := by_key.get((statement.document_id, pointer))) is not None
        ]
    return output
