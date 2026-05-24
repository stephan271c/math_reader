from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
    serialize_statement_index_records,
)
from app.statement_index.schemas import StatementIndexRecord


class StatementIndexService:
    def __init__(self, session: AsyncSession) -> None:
        self.repository = StatementIndexRepository(session)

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
        return serialize_statement_index_record(statement) if statement else None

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
        return serialize_statement_index_records(statements)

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
        return serialize_statement_index_records(statements)

    async def get_resolved_payload(self, *, document_id: UUID) -> dict[str, Any]:
        return {
            "statements": await self.repository.list_payload_statements(
                document_id=document_id
            )
        }
