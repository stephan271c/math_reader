"""Core chat context types shared by request handling, metadata, and rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NotRequired, TypedDict
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfContextMetadata,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.agent.tool.read_file_source import ReadFileSourceRegistry
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.llm_registry.provenance import ModelExecutionRef
from app.chat.context.snapshot import ChatContextRetrySafety, ChatContextRunAccumulator
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
)


@dataclass(frozen=True, slots=True)
class PdfChatContextBaseline:
    """Invocation-owned baseline used to configure one prepared chat run."""

    project_document_snapshots: tuple[ProjectDocumentSnapshot, ...]
    initial_current_pdf: CurrentPdfContext


class PdfChatContext(TypedDict):
    """LangGraph/model/tool boundary payload for prepared PDF context."""

    project_id: str
    currentPdf: CurrentPdfContextMetadata
    agentRuntimeOverride: AgentRuntimeOverride


class PdfChatCorrelationContext(TypedDict):
    correlationRequestId: str
    correlationThreadId: str
    correlationChatMessageId: str
    correlationChatTurnId: str


class PdfChatModelCallContext(PdfChatContext, PdfChatCorrelationContext):
    # Installed once by the app-owned agent adapter for the lifetime of one graph
    # invocation. Runtime context is not graph state, so this process-owned model
    # is never serialized into SQL or a LangGraph checkpoint.
    runModel: NotRequired[BaseChatModel]
    runModelExecutionRef: NotRequired[ModelExecutionRef]
    runProtocolCorrectionAttempted: NotRequired[bool]
    externalSourceCitationRefs: NotRequired[ExternalSourceCitationRefAllocator]
    readFileSources: NotRequired[ReadFileSourceRegistry]
    contextAccumulator: NotRequired[ChatContextRunAccumulator]
    contextRetrySafety: NotRequired[ChatContextRetrySafety]
    authorizedModelToolNames: NotRequired[tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class PreparedPdfChatContext:
    """Immutable domain context retained from turn admission through execution."""

    project_id: UUID
    current_pdf: CurrentPdfContext
    baseline: PdfChatContextBaseline
    agent_runtime_override: AgentRuntimeOverride

    def __init__(
        self,
        *,
        project_id: UUID,
        current_pdf: CurrentPdfContext,
        baseline: PdfChatContextBaseline,
        agent_runtime_override: AgentRuntimeOverride,
    ) -> None:
        if not isinstance(project_id, UUID):
            raise TypeError("prepared PDF chat project ID must be a UUID")
        if not isinstance(current_pdf, CurrentPdfContext):
            raise TypeError("prepared PDF chat current PDF has an invalid type")
        if not isinstance(baseline, PdfChatContextBaseline):
            raise TypeError("prepared PDF chat baseline has an invalid type")
        if not isinstance(agent_runtime_override, AgentRuntimeOverride):
            raise TypeError("prepared PDF chat runtime override has an invalid type")
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "current_pdf", current_pdf)
        object.__setattr__(self, "baseline", baseline)
        object.__setattr__(self, "agent_runtime_override", agent_runtime_override)


def project_pdf_chat_context(context: PreparedPdfChatContext) -> PdfChatContext:
    """Project trusted domain values into the exact LangGraph context payload."""

    return {
        "project_id": str(context.project_id),
        "currentPdf": context.current_pdf.to_metadata(),
        "agentRuntimeOverride": context.agent_runtime_override,
    }
