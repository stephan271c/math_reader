"""Secret-free symbolic extraction references for queued workers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import UnprocessableEntityError
from app.ingestion.schemas import (
    AdmittedExtractionPipelineConfig,
    ResolvedExtractionPipelineConfig,
)
from app.llm_registry.contracts import (
    ApiProtocol,
    ProviderModelRef,
    admit_api_protocol,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind
from doc_processing.llm_io.reasoning import ReasoningEffort, validate_reasoning_effort


ExtractionConfigReferencePayload = dict[str, object]


@dataclass(frozen=True, slots=True)
class ExtractionConfigReference:
    """Captured route identity, or one parsed legacy identity without protocol."""

    model_ref: ProviderModelRef
    chunk_limit: int
    api_protocol: ApiProtocol | None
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
        if self.api_protocol is not None:
            object.__setattr__(
                self,
                "api_protocol",
                admit_api_protocol(self.api_protocol),
            )

    @property
    def provider_slug(self) -> str:
        return self.model_ref.provider_slug

    @property
    def remote_model_id(self) -> str:
        return self.model_ref.remote_model_id

    def to_task_arg(self) -> ExtractionConfigReferencePayload:
        payload: ExtractionConfigReferencePayload = {
            "provider_slug": self.provider_slug,
            "remote_model_id": self.remote_model_id,
            "reasoning_effort": self.reasoning_effort,
            "chunk_limit": self.chunk_limit,
        }
        if self.api_protocol is not None:
            payload["api_protocol"] = self.api_protocol
        return payload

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
    legacy_keys = {
        "provider_slug",
        "remote_model_id",
        "reasoning_effort",
        "chunk_limit",
    }
    if "api_protocol" in value:
        _require_exact_keys(value, legacy_keys | {"api_protocol"})
        api_protocol = admit_api_protocol(value["api_protocol"])
    else:
        _require_exact_keys(value, legacy_keys)
        api_protocol = None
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
        require_statement_extraction_protocol(reference.api_protocol)
        async with self.session_factory() as session:
            route = await LlmRegistryService(session).resolve_model_ref(
                reference.model_ref,
                task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
                settings=self.settings,
                reasoning_effort=reference.reasoning_effort,
                captured_api_protocol=reference.api_protocol,
            )
        return ResolvedExtractionPipelineConfig(
            api_key=route.api_key,
            model=route.remote_model_id,
            provider=(
                "custom_openai"
                if route.provider_slug == "openai-compatible"
                else route.provider_slug
            ),
            base_url=route.base_url,
            chunk_limit=reference.chunk_limit,
            reasoning_effort=route.reasoning_effort,
            adapter_family=route.adapter_family,
        )


def reference_from_admitted_config(
    config: AdmittedExtractionPipelineConfig,
) -> ExtractionConfigReference:
    """Lower an admitted request selection to the sole safe queue identity."""

    api_protocol = admit_api_protocol(config.api_protocol)
    require_statement_extraction_protocol(api_protocol)
    return ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug=config.provider_slug,
            remote_model_id=config.remote_model_id,
        ),
        chunk_limit=config.chunk_limit,
        api_protocol=api_protocol,
        reasoning_effort=validate_reasoning_effort(config.reasoning_effort),
    )


def require_statement_extraction_protocol(
    api_protocol: ApiProtocol | None,
) -> None:
    """Reject a known unsupported extraction protocol before publication."""

    if api_protocol == "responses":
        raise UnprocessableEntityError(
            "Statement extraction supports only Chat Completions models; "
            "API protocol 'responses' is unsupported."
        )


def admit_statement_extraction_reference(
    value: Mapping[str, Any] | ExtractionConfigReference,
) -> ExtractionConfigReference:
    """Parse one publication reference and reject a known Responses route."""

    reference = (
        value
        if isinstance(value, ExtractionConfigReference)
        else parse_extraction_config_reference(value)
    )
    require_statement_extraction_protocol(reference.api_protocol)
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
