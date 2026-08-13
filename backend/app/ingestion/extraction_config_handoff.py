"""Serialize short-lived extraction settings for async pipeline workers.

Request-supplied extraction credentials cannot live only in request memory once
Celery takes over. Handoff plans either persist a transient database row or
send an environment reference that the worker resolves from settings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, TypeAlias, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.schemas import (
    ExtractionConfigSource,
    ResolvedExtractionPipelineConfig,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmRouteRef, LlmTaskKind


ExtractionConfigReferenceKind = Literal["database", "environment"]
ExtractionConfigReferencePayload = dict[str, str]
ExtractionConfigHandoffMode = Literal[
    "request_database",
    "environment_database",
    "environment_task",
]

_HANDOFF_MODE_BY_STATE: dict[
    tuple[ExtractionConfigSource, ExtractionConfigReferenceKind],
    ExtractionConfigHandoffMode,
] = {
    ("registry", "database"): "request_database",
    # Decode-only support for transient rows admitted before the registry cutover.
    ("request", "database"): "request_database",
    ("environment", "database"): "environment_database",
    ("environment", "environment"): "environment_task",
}


@dataclass(frozen=True, slots=True, init=False)
class ExtractionConfigHandoffPlan:
    """Classify a resolved config into one supported worker handoff mode."""

    resolved_config: ResolvedExtractionPipelineConfig
    _mode: ExtractionConfigHandoffMode

    def __init__(self, resolved_config: ResolvedExtractionPipelineConfig) -> None:
        handoff = resolved_config.handoff
        mode = (
            None
            if handoff == "none"
            else _HANDOFF_MODE_BY_STATE.get((resolved_config.source, handoff))
        )
        if mode is None:
            raise ValueError(
                "Unsupported extraction config handoff combination: "
                f"source={resolved_config.source!r}, "
                f"handoff={resolved_config.handoff!r}."
            )
        object.__setattr__(self, "resolved_config", resolved_config)
        object.__setattr__(self, "_mode", mode)

    @classmethod
    def from_resolved_config(
        cls,
        config: ResolvedExtractionPipelineConfig,
    ) -> "ExtractionConfigHandoffPlan":
        return cls(config)

    @property
    def credential_source(self) -> ExtractionConfigSource:
        return self.resolved_config.source

    @property
    def task_handoff(self) -> ExtractionConfigReferenceKind:
        if self._mode == "environment_task":
            return "environment"
        return "database"

    @property
    def requires_database_handoff(self) -> bool:
        return self._mode != "environment_task"

    @property
    def resolves_credentials_from_settings(self) -> bool:
        return self._mode in {"environment_database", "environment_task"}

    def api_key_for_record(self) -> str | None:
        # Decode-only compatibility for direct legacy callers. New API
        # admission produces registry/environment sources and stores no secret.
        if self.resolved_config.source == "request":
            return self.resolved_config.api_key
        return None

    def environment_reference(self) -> "EnvironmentExtractionConfigReference":
        if self._mode != "environment_task":
            raise ValueError("Extraction config plan does not use environment handoff.")
        return EnvironmentExtractionConfigReference()


@dataclass(frozen=True, slots=True)
class DatabaseExtractionConfigReference:
    """Task payload pointing to a transient extraction config database row."""

    config_id: UUID

    @classmethod
    def from_task_arg(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "DatabaseExtractionConfigReference":
        reference = parse_extraction_config_reference(value)
        if not isinstance(reference, cls):
            raise ValueError(
                "Database extraction config reference requires database kind."
            )
        return reference

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        return {"kind": "database", "config_id": str(self.config_id)}


@dataclass(frozen=True, slots=True)
class EnvironmentExtractionConfigReference:
    """Task payload telling the worker to resolve settings from environment."""

    @classmethod
    def from_task_arg(
        cls,
        value: Mapping[str, Any] | None,
    ) -> "EnvironmentExtractionConfigReference":
        reference = parse_extraction_config_reference(value)
        if not isinstance(reference, cls):
            raise ValueError(
                "Environment extraction config reference requires environment kind."
            )
        return reference

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        return {"kind": "environment"}


ExtractionTaskReference: TypeAlias = (
    DatabaseExtractionConfigReference | EnvironmentExtractionConfigReference
)


class ExtractionConfigReference:
    @staticmethod
    def database(config_id: UUID) -> DatabaseExtractionConfigReference:
        return DatabaseExtractionConfigReference(config_id=config_id)

    @staticmethod
    def environment() -> EnvironmentExtractionConfigReference:
        return EnvironmentExtractionConfigReference()

    @staticmethod
    def from_task_arg(
        value: Mapping[str, Any] | None,
    ) -> ExtractionTaskReference:
        return parse_extraction_config_reference(value)


def parse_extraction_config_reference(
    value: Mapping[str, Any] | None,
) -> ExtractionTaskReference:
    """Validate the extraction config reference carried in a task payload."""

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
        return EnvironmentExtractionConfigReference()
    if kind == "database":
        raw_config_id = value.get("config_id")
        if not isinstance(raw_config_id, str) or raw_config_id == "":
            raise ValueError("Database extraction config reference requires config_id.")
        try:
            config_id = UUID(raw_config_id)
        except ValueError as exc:
            raise ValueError("Invalid extraction config reference config_id.") from exc
        return DatabaseExtractionConfigReference(config_id=config_id)
    raise ValueError(
        "Extraction config reference kind must be database or environment."
    )


class ExtractionConfigResolver:
    """Resolve task references at the worker boundary."""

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
        reference = parse_extraction_config_reference(reference_arg)
        if isinstance(reference, EnvironmentExtractionConfigReference):
            return self._environment_extraction_config()
        return await self._database_extraction_config(
            reference.config_id,
            document_id=document_id,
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
            if source == "registry":
                if (
                    record.provider_id is None
                    or record.credential_id is None
                    or record.model_id is None
                ):
                    raise ValueError(
                        "Registry extraction config is missing route references."
                    )
                route = await LlmRegistryService(session).resolve_route(
                    LlmTaskKind.STATEMENT_EXTRACTION,
                    settings=self.settings,
                    route_ref=LlmRouteRef(
                        provider_id=record.provider_id,
                        credential_id=record.credential_id,
                        model_id=record.model_id,
                    ),
                )
                api_key = route.api_key
            elif source == "environment":
                api_key = self.settings.app_extraction_llm_api_key
            else:
                api_key = record.api_key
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
                provider_id=record.provider_id,
                credential_id=record.credential_id,
                model_id=record.model_id,
            )
            # Consumption records that the worker observed the handoff; expiry
            # and pruning still own physical row lifetime.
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
    if value in {"registry", "request", "environment"}:
        return cast(ExtractionConfigSource, value)
    raise ValueError(
        "Extraction config source must be registry, request, or environment."
    )
