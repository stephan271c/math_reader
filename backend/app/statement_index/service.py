from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.models import DocumentStatement
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
    serialize_statement_index_records,
)
from app.statement_index.schemas import StatementIndexRecord


class StatementIndexService:
    def __init__(self, session: AsyncSession) -> None:
        self.repository = StatementIndexRepository(session)

    async def _statement_index_map(
        self,
        *,
        document_id: UUID,
    ) -> dict[int, DocumentStatement]:
        statements = await self.repository.list_all_by_document(document_id=document_id)
        return {statement.statement_index: statement for statement in statements}

    async def replace_for_document(
        self,
        *,
        document_id: UUID,
        resolved_statements_json: dict[str, Any],
        ocr_markdown: str | None = None,
    ) -> None:
        await self.repository.replace_for_document(
            document_id=document_id,
            resolved_statements_json=resolved_statements_json,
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
        statement = await self.repository.get_statement(
            document_id=document_id,
            statement_index=statement_index,
        )
        if statement is None:
            return None
        return serialize_statement_index_record(
            statement,
            statement_by_index=await self._statement_index_map(document_id=document_id),
        )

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
        statement_by_index = await self._statement_index_map(document_id=document_id)
        records = serialize_statement_index_records(
            statements,
            statement_by_index=statement_by_index,
        )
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
        return serialize_statement_index_records(
            statements,
            statement_by_index=await self._statement_index_map(document_id=document_id),
        )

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
        return serialize_statement_index_records(
            statements,
            statement_by_index=await self._statement_index_map(document_id=document_id),
        )

    async def list_by_document(
        self,
        *,
        document_id: UUID,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StatementIndexRecord]:
        statements = await self.repository.list_by_document(
            document_id=document_id,
            limit=limit,
            offset=offset,
        )
        if not statements:
            return []
        return serialize_statement_index_records(
            statements,
            statement_by_index=await self._statement_index_map(document_id=document_id),
        )

    async def get_resolved_payload(self, *, document_id: UUID) -> dict[str, Any]:
        return {
            "statements": await self.repository.list_payload_statements(
                document_id=document_id
            )
        }
