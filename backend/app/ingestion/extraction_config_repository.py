from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingestion.models import ExtractionPipelineConfigRecord
from app.ingestion.schemas import ResolvedExtractionPipelineConfig


class ExtractionPipelineConfigRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        config: ResolvedExtractionPipelineConfig,
        expires_at: datetime,
    ) -> ExtractionPipelineConfigRecord:
        record = ExtractionPipelineConfigRecord(
            document_id=document_id,
            source=config.source,
            # Plaintext is a temporary DB handoff because there is no encryption
            # helper here yet. Request keys must expire at expires_at and are stored
            # only to keep secrets out of Celery/Redis task transport.
            api_key=config.api_key if config.source == "request" else None,
            model=config.model,
            provider=config.provider,
            base_url=config.base_url,
            chunk_limit=config.chunk_limit,
            reasoning_effort=config.reasoning_effort,
            expires_at=expires_at,
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def get_valid_for_document(
        self,
        config_id: UUID,
        *,
        document_id: UUID,
        now: datetime,
    ) -> ExtractionPipelineConfigRecord | None:
        return await self.session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.id == config_id,
                ExtractionPipelineConfigRecord.document_id == document_id,
                ExtractionPipelineConfigRecord.expires_at >= now,
            )
        )

    async def delete_expired(self, *, now: datetime) -> int:
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.expires_at < now
            )
        )
        return result.rowcount or 0
