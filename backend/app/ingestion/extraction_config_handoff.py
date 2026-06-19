from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.maintenance import best_effort_prune_expired_extraction_configs
from app.ingestion.schemas import (
    ExtractionConfigSource,
    ResolvedExtractionPipelineConfig,
)


ExtractionConfigReferenceKind = Literal["database", "environment"]
ExtractionConfigReferencePayload = dict[str, str]


@dataclass(frozen=True, slots=True)
class ExtractionConfigReference:
    kind: ExtractionConfigReferenceKind
    config_id: UUID | None = None

    @classmethod
    def database(cls, config_id: UUID) -> "ExtractionConfigReference":
        return cls(kind="database", config_id=config_id)

    @classmethod
    def environment(cls) -> "ExtractionConfigReference":
        return cls(kind="environment")

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        if self.kind == "environment":
            return {"kind": "environment"}
        if self.config_id is None:
            raise ValueError("Database extraction config reference requires config_id.")
        return {"kind": "database", "config_id": str(self.config_id)}

    @classmethod
    def from_task_arg(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "ExtractionConfigReference":
        if value is None:
            raise ValueError(
                "Statement extraction requires an extraction config reference."
            )
        if not isinstance(value, Mapping):
            raise ValueError("Extraction config reference must be an object.")

        kind = value.get("kind")
        if kind == "environment":
            if "config_id" in value and value.get("config_id") not in (None, ""):
                raise ValueError(
                    "Environment extraction config reference must not include config_id."
                )
            return cls.environment()
        if kind == "database":
            raw_config_id = value.get("config_id")
            if not isinstance(raw_config_id, str) or raw_config_id == "":
                raise ValueError(
                    "Database extraction config reference requires config_id."
                )
            try:
                config_id = UUID(raw_config_id)
            except ValueError as exc:
                raise ValueError(
                    "Invalid extraction config reference config_id."
                ) from exc
            return cls.database(config_id)
        raise ValueError(
            "Extraction config reference kind must be database or environment."
        )


class ExtractionConfigResolver:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings

    async def resolve_task_reference(
        self,
        reference_arg: Mapping[str, Any] | None,
        *,
        document_id: UUID,
    ) -> ResolvedExtractionPipelineConfig:
        try:
            reference = ExtractionConfigReference.from_task_arg(reference_arg)
            if reference.kind == "environment":
                return self._environment_extraction_config()
            if reference.config_id is None:
                raise ValueError(
                    "Database extraction config reference requires config_id."
                )
            return await self._database_extraction_config(
                reference.config_id,
                document_id=document_id,
            )
        finally:
            await best_effort_prune_expired_extraction_configs(
                self.session_factory,
                now=datetime.now(UTC),
            )

    async def _database_extraction_config(
        self,
        config_id: UUID,
        *,
        document_id: UUID,
    ) -> ResolvedExtractionPipelineConfig:
        now = datetime.now(UTC)
        async with self.session_factory() as session:
            repository = ExtractionPipelineConfigRepository(session)
            record = await repository.get_valid_for_document(
                config_id,
                document_id=document_id,
                now=now,
            )
            if record is None:
                raise ValueError("Extraction config was not found or has expired.")

            source = _extraction_config_source(record.source)
            api_key = (
                self.settings.app_extraction_llm_api_key
                if source == "environment"
                else record.api_key
            )
            if api_key is None:
                raise ValueError("Extraction config requires api_key.")
            config = ResolvedExtractionPipelineConfig(
                api_key=api_key,
                model=record.model,
                provider=record.provider,
                base_url=record.base_url,
                chunk_limit=record.chunk_limit,
                reasoning_effort=record.reasoning_effort,
                source=source,
                handoff="database",
            )
            await repository.mark_consumed(
                config_id=config_id,
                consumed_at=now,
            )
            await session.commit()
        return config

    def _environment_extraction_config(self) -> ResolvedExtractionPipelineConfig:
        return ResolvedExtractionPipelineConfig.model_validate(
            {
                "api_key": self.settings.app_extraction_llm_api_key,
                "model": self.settings.app_extraction_llm_model,
                "provider": self.settings.app_extraction_llm_provider or "openai",
                "base_url": self.settings.app_extraction_llm_base_url,
                "chunk_limit": self.settings.app_extraction_chunk_max_chars,
                "reasoning_effort": self.settings.app_extraction_llm_reasoning_effort,
                "source": "environment",
                "handoff": "environment",
            }
        )


def _extraction_config_source(value: str) -> ExtractionConfigSource:
    if value == "request" or value == "environment":
        return value
    raise ValueError("Extraction config source must be request or environment.")
