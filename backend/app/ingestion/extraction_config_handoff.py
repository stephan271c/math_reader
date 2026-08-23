"""Compact, non-secret extraction execution references for queued workers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.llm_registry.contracts import admit_http_base_url
from app.llm_registry.service import LlmRegistryService
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


ExtractionConfigReferenceKind = Literal["model", "environment"]
ExtractionConfigReferencePayload = dict[str, object]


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
class EmergencyExtractionExecutionConfig:
    """Frozen non-secret route and reasoning facts for emergency extraction."""

    provider_slug: str
    remote_model_id: str
    adapter_family: str
    base_url: str
    reasoning_effort: ReasoningEffort | None = None

    def to_task_arg(self) -> dict[str, str | None]:
        return {
            "provider_slug": self.provider_slug,
            "remote_model_id": self.remote_model_id,
            "adapter_family": self.adapter_family,
            "base_url": self.base_url,
            "reasoning_effort": self.reasoning_effort,
        }


@dataclass(frozen=True, slots=True)
class EnvironmentExtractionConfigReference:
    """Explicit frozen emergency route plus worker-resolved current credential."""

    execution: EmergencyExtractionExecutionConfig
    chunk_limit: int

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        return {
            "variant": "environment",
            "execution": self.execution.to_task_arg(),
            "chunk_limit": self.chunk_limit,
        }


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
        *,
        provider_slug: str,
        remote_model_id: str,
        adapter_family: str,
        base_url: str,
        chunk_limit: int,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> EnvironmentExtractionConfigReference:
        return EnvironmentExtractionConfigReference(
            execution=EmergencyExtractionExecutionConfig(
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                adapter_family=adapter_family,
                base_url=base_url,
                reasoning_effort=reasoning_effort,
            ),
            chunk_limit=chunk_limit,
        )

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
        _require_exact_keys(value, {"variant", "execution", "chunk_limit"})
        chunk_limit = _optional_positive_int(value.get("chunk_limit"), "chunk_limit")
        if chunk_limit is None:
            raise ValueError("Environment extraction reference requires chunk_limit.")
        execution = _emergency_execution_config(value.get("execution"))
        return EnvironmentExtractionConfigReference(
            execution=execution,
            chunk_limit=chunk_limit,
        )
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
            route = await LlmRegistryService(session).resolve_admitted_model(
                model_id=reference.model_id,
                reasoning_effort=reference.reasoning_effort,
            )
        api_key = route.api_key
        return ResolvedExtractionPipelineConfig(
            api_key=api_key,
            model=route.remote_model_id,
            provider=route.provider_slug,
            base_url=route.base_url,
            chunk_limit=reference.chunk_limit,
            reasoning_effort=route.reasoning_effort,
            source="registry",
            model_id=route.model_id,
            adapter_family=route.adapter_family,
        )

    def _environment_extraction_config(
        self,
        reference: EnvironmentExtractionConfigReference,
    ) -> ResolvedExtractionPipelineConfig:
        execution = reference.execution
        return ResolvedExtractionPipelineConfig.model_validate(
            {
                "api_key": self.settings.app_extraction_llm_api_key,
                "model": execution.remote_model_id,
                "provider": execution.provider_slug,
                "base_url": execution.base_url,
                "chunk_limit": reference.chunk_limit,
                "reasoning_effort": execution.reasoning_effort,
                "source": "environment",
                "adapter_family": execution.adapter_family,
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
        if config.adapter_family is None:
            raise ValueError("Environment extraction config requires adapter_family.")
        return EnvironmentExtractionConfigReference(
            execution=EmergencyExtractionExecutionConfig(
                provider_slug=config.provider,
                remote_model_id=config.model,
                adapter_family=config.adapter_family,
                base_url=config.base_url,
                reasoning_effort=cast(
                    ReasoningEffort | None,
                    config.reasoning_effort,
                ),
            ),
            chunk_limit=config.chunk_limit,
        )
    raise ValueError("Request-owned extraction credentials cannot be queued.")


def _optional_positive_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Extraction execution reference {field} must be positive.")
    return value


def _emergency_execution_config(value: object) -> EmergencyExtractionExecutionConfig:
    if not isinstance(value, Mapping):
        raise ValueError("Environment extraction execution must be an object.")
    _require_exact_keys(
        value,
        {
            "provider_slug",
            "remote_model_id",
            "adapter_family",
            "base_url",
            "reasoning_effort",
        },
    )
    provider_slug = _required_identity(value.get("provider_slug"), "provider_slug", 64)
    remote_model_id = _required_identity(
        value.get("remote_model_id"), "remote_model_id", 512
    )
    adapter_family = _required_identity(
        value.get("adapter_family"), "adapter_family", 64
    )
    base_url = admit_http_base_url(value.get("base_url"))
    if base_url is None:
        raise ValueError("Environment extraction execution requires base_url.")
    return EmergencyExtractionExecutionConfig(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        adapter_family=adapter_family,
        base_url=base_url,
        reasoning_effort=validate_reasoning_effort(value.get("reasoning_effort")),
    )


def _required_identity(value: object, field: str, limit: int) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
        or len(value) > limit
    ):
        raise ValueError(f"Environment extraction execution {field} is invalid.")
    return value


def _require_exact_keys(value: Mapping[str, Any], allowed: set[str]) -> None:
    unexpected = set(value) - allowed
    if unexpected:
        raise ValueError(
            "Extraction execution reference contains unsupported fields: "
            + ", ".join(sorted(unexpected))
        )
