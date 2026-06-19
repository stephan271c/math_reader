from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select, update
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
        expires_at = _require_aware_utc(expires_at)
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
        now = _require_aware_utc(now)
        return await self.session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.id == config_id,
                ExtractionPipelineConfigRecord.document_id == document_id,
                ExtractionPipelineConfigRecord.expires_at >= now,
            )
        )

    async def mark_consumed(
        self,
        *,
        config_id: UUID,
        consumed_at: datetime,
    ) -> None:
        consumed_at = _require_aware_utc(consumed_at)
        await self.session.execute(
            update(ExtractionPipelineConfigRecord)
            .where(ExtractionPipelineConfigRecord.id == config_id)
            .values(consumed_at=consumed_at)
        )

    async def delete_config(self, *, config_id: UUID) -> int:
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.id == config_id
            )
        )
        return _dml_rowcount(result)

    async def delete_configs_for_document(self, *, document_id: UUID) -> int:
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == document_id
            )
        )
        return _dml_rowcount(result)

    async def prune_expired(self, *, now: datetime) -> int:
        now = _require_aware_utc(now)
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.expires_at < now
            )
        )
        return _dml_rowcount(result)

    async def delete_expired(self, *, now: datetime) -> int:
        return await self.prune_expired(now=now)


def _require_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Extraction config timestamps must be timezone-aware.")
    return value.astimezone(UTC)


def _dml_rowcount(result: object) -> int:
    rowcount = getattr(result, "rowcount", None)
    if rowcount is None:
        return 0
    if not isinstance(rowcount, int):
        raise TypeError("DML rowcount must be an integer.")
    return rowcount
