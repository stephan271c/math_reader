"""Compact, non-secret extraction execution references for queued workers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.llm_registry.models import LlmProviderModel
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmRouteRef, LlmTaskKind
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


ExtractionConfigReferenceKind = Literal["model", "environment"]
ExtractionConfigReferencePayload = dict[str, str | int | None]


@dataclass(frozen=True, slots=True)
class ModelExtractionConfigReference:
    """A compact registry-model execution identity plus chunk planning option."""

    model_id: UUID
    chunk_limit: int
    reasoning_effort: ReasoningEffort | None = None

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        return {
            "variant": "model",
            "model_id": str(self.model_id),
            "chunk_limit": self.chunk_limit,
            "reasoning_effort": self.reasoning_effort,
        }


@dataclass(frozen=True, slots=True)
class EnvironmentExtractionConfigReference:
    """Explicit worker-settings execution variant; never a registry fallback."""

    chunk_limit: int | None = None

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        payload: ExtractionConfigReferencePayload = {"variant": "environment"}
        if self.chunk_limit is not None:
            payload["chunk_limit"] = self.chunk_limit
        return payload


ExtractionTaskReference: TypeAlias = (
    ModelExtractionConfigReference | EnvironmentExtractionConfigReference
)


class ExtractionConfigReference:
    @staticmethod
    def model(
        model_id: UUID,
        *,
        chunk_limit: int,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> ModelExtractionConfigReference:
        return ModelExtractionConfigReference(
            model_id=model_id,
            chunk_limit=chunk_limit,
            reasoning_effort=reasoning_effort,
        )

    @staticmethod
    def environment(
        *, chunk_limit: int | None = None
    ) -> EnvironmentExtractionConfigReference:
        return EnvironmentExtractionConfigReference(chunk_limit=chunk_limit)

    @staticmethod
    def from_task_arg(
        value: Mapping[str, Any] | None,
    ) -> ExtractionTaskReference:
        return parse_extraction_config_reference(value)


def parse_extraction_config_reference(
    value: Mapping[str, Any] | None,
) -> ExtractionTaskReference:
    """Admit only the two closed, non-secret queue payload variants."""

    if value is None:
        raise ValueError("Statement extraction requires an execution reference.")
    if not isinstance(value, Mapping):
        raise ValueError("Extraction execution reference must be an object.")
    variant = value.get("variant")
    if variant == "environment":
        _require_exact_keys(value, {"variant", "chunk_limit"})
        chunk_limit = _optional_positive_int(value.get("chunk_limit"), "chunk_limit")
        return EnvironmentExtractionConfigReference(chunk_limit=chunk_limit)
    if variant == "model":
        _require_exact_keys(
            value,
            {"variant", "model_id", "chunk_limit", "reasoning_effort"},
        )
        raw_model_id = value.get("model_id")
        if not isinstance(raw_model_id, str) or not raw_model_id:
            raise ValueError("Model extraction reference requires model_id.")
        try:
            model_id = UUID(raw_model_id)
        except ValueError as exc:
            raise ValueError("Invalid extraction model_id.") from exc
        chunk_limit = _optional_positive_int(value.get("chunk_limit"), "chunk_limit")
        if chunk_limit is None:
            raise ValueError("Model extraction reference requires chunk_limit.")
        return ModelExtractionConfigReference(
            model_id=model_id,
            chunk_limit=chunk_limit,
            reasoning_effort=validate_reasoning_effort(value.get("reasoning_effort")),
        )
    raise ValueError(
        "Extraction execution reference variant must be model or environment."
    )


class ExtractionConfigResolver:
    """Resolve current credentials at the worker from a non-secret reference."""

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
        del document_id
        reference = parse_extraction_config_reference(reference_arg)
        if isinstance(reference, EnvironmentExtractionConfigReference):
            return self._environment_extraction_config(reference)
        async with self.session_factory() as session:
            model = await session.scalar(
                select(LlmProviderModel).where(
                    LlmProviderModel.id == reference.model_id
                )
            )
            if model is None:
                raise ValueError("Referenced extraction model was not found.")
            route = await LlmRegistryService(session).resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=self.settings,
                route_ref=LlmRouteRef(
                    provider_id=model.provider_id,
                    model_id=model.id,
                ),
                reasoning_effort=reference.reasoning_effort,
            )
        api_key = route.api_key
        if api_key is None:
            raise ValueError("Extraction model requires an API-key connection.")
        return ResolvedExtractionPipelineConfig(
            api_key=api_key,
            model=route.remote_model_id,
            provider=route.provider_slug,
            base_url=route.base_url,
            chunk_limit=reference.chunk_limit,
            reasoning_effort=route.reasoning_effort,
            source="registry",
            provider_id=route.provider_id,
            model_id=route.model_id,
        )

    def _environment_extraction_config(
        self,
        reference: EnvironmentExtractionConfigReference,
    ) -> ResolvedExtractionPipelineConfig:
        return ResolvedExtractionPipelineConfig.model_validate(
            {
                "api_key": self.settings.app_extraction_llm_api_key,
                "model": self.settings.app_extraction_llm_model,
                "provider": self.settings.app_extraction_llm_provider or "openai",
                "base_url": self.settings.app_extraction_llm_base_url,
                "chunk_limit": (
                    reference.chunk_limit
                    or self.settings.app_extraction_chunk_max_chars
                ),
                "reasoning_effort": self.settings.app_extraction_llm_reasoning_effort,
                "source": "environment",
            }
        )


def reference_from_resolved_config(
    config: ResolvedExtractionPipelineConfig,
) -> ExtractionTaskReference:
    """Lower a request-time route to one safe queue identity."""

    if config.source == "registry":
        if config.model_id is None:
            raise ValueError("Registry extraction config requires model_id.")
        return ModelExtractionConfigReference(
            model_id=config.model_id,
            chunk_limit=config.chunk_limit,
            reasoning_effort=cast(ReasoningEffort | None, config.reasoning_effort),
        )
    if config.source == "environment":
        return EnvironmentExtractionConfigReference(chunk_limit=config.chunk_limit)
    raise ValueError("Request-owned extraction credentials cannot be queued.")


def _optional_positive_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Extraction execution reference {field} must be positive.")
    return value


def _require_exact_keys(value: Mapping[str, Any], allowed: set[str]) -> None:
    unexpected = set(value) - allowed
    if unexpected:
        raise ValueError(
            "Extraction execution reference contains unsupported fields: "
            + ", ".join(sorted(unexpected))
        )
