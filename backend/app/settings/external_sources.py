"""Durable, shared preferences for external-source access."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.external_sources.models import (
    ExternalSourcePreferenceSource,
    ExternalSourceSetting,
)


EXTERNAL_SOURCE_DEFAULTS: tuple[tuple[ExternalSourcePreferenceSource, bool], ...] = (
    (ExternalSourcePreferenceSource.NLAB, True),
    (ExternalSourcePreferenceSource.STACKS, True),
    (ExternalSourcePreferenceSource.ARXIV, True),
    (ExternalSourcePreferenceSource.WIKIPEDIA, False),
)


class ExternalSourceSettingResponse(BaseModel):
    """Committed external-source preference returned to API clients."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    source: ExternalSourcePreferenceSource
    enabled: bool
    preference_version: int
    created_at: datetime
    updated_at: datetime


class ExternalSourceSettingUpdate(BaseModel):
    """The only mutable field in an external-source preference."""

    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool


@dataclass(slots=True)
class ExternalSourceSettingsService:
    """Repair, list, and update settings in one request-scoped session."""

    session: AsyncSession

    async def list(self) -> tuple[ExternalSourceSetting, ...]:
        await self._repair_missing_rows()
        await self.session.commit()
        return await self._ordered_rows()

    async def update(
        self,
        source: ExternalSourcePreferenceSource,
        *,
        enabled: bool,
    ) -> ExternalSourceSetting:
        await self._repair_missing_rows()
        setting = await self.session.scalar(
            select(ExternalSourceSetting)
            .where(ExternalSourceSetting.source == source.value)
            .with_for_update()
        )
        if setting is None:  # pragma: no cover - repair and the table constraint agree
            raise RuntimeError(
                f"External-source preference repair failed for {source}."
            )
        if setting.enabled != enabled:
            setting.enabled = enabled
            setting.preference_version += 1
        await self.session.commit()
        await self.session.refresh(setting)
        return setting

    async def _repair_missing_rows(self) -> None:
        values = [
            {
                "source": source.value,
                "enabled": enabled,
                "preference_version": 1,
            }
            for source, enabled in EXTERNAL_SOURCE_DEFAULTS
        ]
        dialect_name = self.session.bind.dialect.name if self.session.bind else ""
        if dialect_name == "postgresql":
            statement = postgresql_insert(ExternalSourceSetting).values(values)
            statement = statement.on_conflict_do_nothing(index_elements=["source"])
        elif dialect_name == "sqlite":
            statement = sqlite_insert(ExternalSourceSetting).values(values)
            statement = statement.on_conflict_do_nothing(index_elements=["source"])
        else:  # The application supports PostgreSQL; SQLite is the test boundary.
            raise RuntimeError(
                f"Unsupported settings database dialect: {dialect_name or 'unknown'}"
            )
        await self.session.execute(statement)

    async def _ordered_rows(self) -> tuple[ExternalSourceSetting, ...]:
        rows = {
            row.source: row
            for row in (await self.session.scalars(select(ExternalSourceSetting))).all()
        }
        return tuple(rows[source.value] for source, _ in EXTERNAL_SOURCE_DEFAULTS)


__all__ = [
    "EXTERNAL_SOURCE_DEFAULTS",
    "ExternalSourceSettingResponse",
    "ExternalSourceSettingUpdate",
    "ExternalSourceSettingsService",
]
