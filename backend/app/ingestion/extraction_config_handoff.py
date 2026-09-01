"""Secret-free symbolic extraction references for queued workers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.ingestion.schemas import (
    AdmittedExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
)
from app.llm_registry.contracts import (
    ApiProtocol,
    ProviderModelRef,
    admit_api_protocol,
)
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind
from doc_processing.llm_io.reasoning import (
    ReasoningControlKind,
    ReasoningEffort,
    normalize_reasoning_control,
    validate_reasoning_effort,
)


ExtractionConfigReferencePayload = dict[str, object]


@dataclass(frozen=True, slots=True)
class ExtractionConfigReference:
    """Captured route identity for the current closed queue payload."""

    model_ref: ProviderModelRef
    chunk_limit: int
    api_protocol: ApiProtocol
    reasoning_control_kind: ReasoningControlKind | None
    reasoning_effort: ReasoningEffort | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.chunk_limit, int)
            or isinstance(self.chunk_limit, bool)
            or self.chunk_limit <= 0
        ):
            raise ValueError(
                "Extraction config reference chunk_limit must be positive."
            )
        object.__setattr__(
            self,
            "reasoning_effort",
            validate_reasoning_effort(self.reasoning_effort),
        )
        object.__setattr__(
            self,
            "api_protocol",
            admit_api_protocol(self.api_protocol),
        )
        if self.reasoning_control_kind not in {None, "effort", "toggle"}:
            raise ValueError("Extraction reasoning control kind is invalid.")
        normalize_reasoning_control(
            reasoning_effort=self.reasoning_effort,
            control_kind=self.reasoning_control_kind,
        )

    @property
    def provider_slug(self) -> str:
        return self.model_ref.provider_slug

    @property
    def remote_model_id(self) -> str:
        return self.model_ref.remote_model_id

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        return {
            "provider_slug": self.provider_slug,
            "remote_model_id": self.remote_model_id,
            "api_protocol": self.api_protocol,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_control_kind": self.reasoning_control_kind,
            "chunk_limit": self.chunk_limit,
        }

    @staticmethod
    def from_task_arg(
        value: Mapping[str, Any] | None,
    ) -> ExtractionConfigReference:
        return parse_extraction_config_reference(value)


def parse_extraction_config_reference(
    value: Mapping[str, Any] | None,
) -> ExtractionConfigReference:
    """Admit only the closed symbolic queue payload."""

    if value is None:
        raise ValueError("Statement extraction requires an execution reference.")
    if not isinstance(value, Mapping):
        raise ValueError("Extraction execution reference must be an object.")
    required_keys = {
        "provider_slug",
        "remote_model_id",
        "api_protocol",
        "reasoning_effort",
        "reasoning_control_kind",
        "chunk_limit",
    }
    _require_exact_keys(value, required_keys)
    api_protocol = admit_api_protocol(value["api_protocol"])
    chunk_limit = value.get("chunk_limit")
    if (
        not isinstance(chunk_limit, int)
        or isinstance(chunk_limit, bool)
        or chunk_limit <= 0
    ):
        raise ValueError("Extraction execution reference chunk_limit must be positive.")
    return ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug=value["provider_slug"],
            remote_model_id=value["remote_model_id"],
        ),
        chunk_limit=chunk_limit,
        api_protocol=api_protocol,
        reasoning_effort=validate_reasoning_effort(value.get("reasoning_effort")),
        reasoning_control_kind=_reasoning_control_kind(value["reasoning_control_kind"]),
    )


class ExtractionConfigResolver:
    """Resolve current provider state at worker execution time."""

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
        async with self.session_factory() as session:
            route = await LlmTaskRouter(session).resolve_captured_reference(
                reference.model_ref,
                task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
                settings=self.settings,
                reasoning_effort=reference.reasoning_effort,
                captured_api_protocol=reference.api_protocol,
                captured_reasoning_control_kind=(reference.reasoning_control_kind),
            )
        return ResolvedExtractionPipelineConfig(
            api_key=route.api_key,
            provider_slug=route.provider_slug,
            model=route.remote_model_id,
            provider=(
                "custom_openai"
                if route.provider_slug in {"openai-compatible", "opencode"}
                else route.provider_slug
            ),
            base_url=route.base_url,
            api_protocol=route.api_protocol,
            chunk_limit=reference.chunk_limit,
            reasoning_effort=route.reasoning_effort,
            reasoning_control_kind=route.reasoning_control_kind,
            adapter_family=route.adapter_family,
        )


def reference_from_admitted_config(
    config: AdmittedExtractionPipelineConfig,
) -> ExtractionConfigReference:
    """Lower an admitted request selection to the sole safe queue identity."""

    api_protocol = admit_api_protocol(config.api_protocol)
    return ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug=config.provider_slug,
            remote_model_id=config.remote_model_id,
        ),
        chunk_limit=config.chunk_limit,
        api_protocol=api_protocol,
        reasoning_effort=validate_reasoning_effort(config.reasoning_effort),
        reasoning_control_kind=config.reasoning_control_kind,
    )


def admit_statement_extraction_reference(
    value: Mapping[str, Any] | ExtractionConfigReference,
) -> ExtractionConfigReference:
    """Parse one closed publication reference."""

    reference = (
        value
        if isinstance(value, ExtractionConfigReference)
        else parse_extraction_config_reference(value)
    )
    return reference


def _require_exact_keys(value: Mapping[str, Any], allowed: set[str]) -> None:
    unexpected = set(value) - allowed
    if unexpected:
        raise ValueError(
            "Extraction execution reference contains unsupported fields: "
            + ", ".join(sorted(unexpected))
        )
    missing = allowed - set(value)
    if missing:
        raise ValueError(
            "Extraction execution reference is missing required fields: "
            + ", ".join(sorted(missing))
        )


def _reasoning_control_kind(value: object) -> ReasoningControlKind | None:
    if value is None:
        return None
    if value not in {"effort", "toggle"}:
        raise ValueError("Extraction reasoning control kind is invalid.")
    return cast(ReasoningControlKind, value)
