"""Persistence boundary for transient extraction config handoff rows."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.ingestion.models import ExtractionPipelineConfigRecord

if TYPE_CHECKING:
    from app.ingestion.extraction_config_handoff import ExtractionConfigHandoffPlan


class ExtractionPipelineConfigRepository:
    """Store and expire extraction settings passed to async workers."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        document_id: UUID,
        plan: ExtractionConfigHandoffPlan,
        expires_at: datetime,
    ) -> ExtractionPipelineConfigRecord:
        expires_at = _require_aware_utc(expires_at)
        config = plan.resolved_config
        record = ExtractionPipelineConfigRecord(
            document_id=document_id,
            source=plan.credential_source,
            provider_id=config.provider_id,
            credential_id=config.credential_id,
            model_id=config.model_id,
            api_key=plan.api_key_for_record(),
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
        """Load a handoff row only while it still belongs to the document."""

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
        return dml_rowcount(result)

    async def delete_configs_for_document(self, *, document_id: UUID) -> int:
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == document_id
            )
        )
        return dml_rowcount(result)

    async def prune_expired(self, *, now: datetime) -> int:
        now = _require_aware_utc(now)
        result = await self.session.execute(
            delete(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.expires_at < now
            )
        )
        return dml_rowcount(result)


def _require_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Extraction config timestamps must be timezone-aware.")
    return value.astimezone(UTC)
