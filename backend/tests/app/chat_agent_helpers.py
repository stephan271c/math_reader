from __future__ import annotations

from uuid import UUID, uuid4

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import Runnable
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import (
    PdfChatContext,
    PdfChatContextBaseline,
    PdfChatContextBaselineMetadata,
    PdfChatModelCallContext,
    PreparedPdfChatContext,
)
from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.models import DocumentChunk
from tests.ocr_fixtures import canonical_ocr_payload


class ScriptedToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        del tools, tool_choice, kwargs
        return self


_DEFAULT_OBSERVABILITY_UUID = object()


def _pdf_chat_context(
    *,
    project_id: str,
    selections: list[ChatSelectionSnapshot] | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    agent_reasoning_effort: str | None = None,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
) -> PdfChatContext:
    route_values = (agent_model, agent_provider, agent_base_url)
    if all(value is None for value in route_values):
        route = None
    elif any(value is None for value in route_values):
        raise ValueError("Test agent route overrides must be complete.")
    else:
        route = AgentRouteOverride(
            model=agent_model,
            provider=agent_provider,
            base_url=agent_base_url,
        )
    return {
        "project_id": project_id,
        "selections": [] if selections is None else selections,
        "currentPdf": current_pdf.to_metadata(),
        "contextBaseline": context_baseline
        or _pdf_chat_context_baseline(
            current_pdf=current_pdf,
        ),
        "agentRuntimeOverride": AgentRuntimeOverride(
            route=route,
            api_key=agent_api_key,
            reasoning_effort=agent_reasoning_effort,
        ),
    }


def _pdf_chat_context_baseline(
    *,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
) -> PdfChatContextBaselineMetadata:
    baseline_document_id = current_pdf.document_id

    project_document_snapshots = []
    if baseline_document_id is not None:
        title = current_pdf.name or "Current PDF"
        project_document_snapshots = [
            {
                "id": baseline_document_id,
                "title": title,
                "status": "uploaded",
                "checksum_sha256": None,
                "source_pdf_sha256": None,
                "ocr_markdown_sha256": None,
                "ocr_blocks_sha256": None,
            }
        ]

    return {
        "schemaVersion": 3,
        "projectDocumentSnapshots": project_document_snapshots,
        "initialCurrentPdf": current_pdf.to_metadata(),
    }


def _prepared_pdf_chat_context(
    *,
    project_id: UUID,
    selections: list[ChatSelectionSnapshot] | None = None,
    agent_runtime_override: AgentRuntimeOverride = AgentRuntimeOverride(),
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
) -> PreparedPdfChatContext:
    return PreparedPdfChatContext(
        project_id=project_id,
        selections=() if selections is None else selections,
        current_pdf=current_pdf,
        baseline=PdfChatContextBaseline.from_metadata(
            context_baseline or _pdf_chat_context_baseline(current_pdf=current_pdf)
        ),
        agent_runtime_override=agent_runtime_override,
    )


def _pdf_chat_model_call_context(
    *,
    project_id: str,
    selections: list[ChatSelectionSnapshot] | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    agent_reasoning_effort: str | None = None,
    current_pdf: CurrentPdfContext = CurrentPdfContext(),
    context_baseline: PdfChatContextBaselineMetadata | None = None,
    observability_request_id: str = "req_pdf_chat_test",
    observability_thread_id: str | object = _DEFAULT_OBSERVABILITY_UUID,
    observability_chat_message_id: str | object = _DEFAULT_OBSERVABILITY_UUID,
    observability_chat_turn_id: str | object = _DEFAULT_OBSERVABILITY_UUID,
) -> PdfChatModelCallContext:
    context: PdfChatModelCallContext = {
        **_pdf_chat_context(
            project_id=project_id,
            selections=selections,
            agent_model=agent_model,
            agent_api_key=agent_api_key,
            agent_provider=agent_provider,
            agent_base_url=agent_base_url,
            agent_reasoning_effort=agent_reasoning_effort,
            current_pdf=current_pdf,
            context_baseline=context_baseline,
        ),
        "observabilityRequestId": observability_request_id,
        "observabilityThreadId": _observability_uuid_or_default(
            observability_thread_id
        ),
        "observabilityChatMessageId": _observability_uuid_or_default(
            observability_chat_message_id
        ),
        "observabilityChatTurnId": _observability_uuid_or_default(
            observability_chat_turn_id
        ),
    }
    return context


def _observability_uuid_or_default(value: str | object) -> str:
    if value is _DEFAULT_OBSERVABILITY_UUID:
        return str(uuid4())
    if not isinstance(value, str):
        raise TypeError("Observability UUID test value must be a string.")
    return value


async def _seed_ready_document(
    session_factory,
    document_id: str,
    markdown: str | None = None,
) -> None:
    async with session_factory() as session:
        document = await session.scalar(
            select(Document)
            .options(selectinload(Document.artifact), selectinload(Document.chunks))
            .where(Document.id == UUID(document_id))
        )
        assert document is not None
        document.status = DocumentStatus.ocr_ready
        artifact = document.artifact
        if artifact is None:
            artifact = DocumentArtifact(document_id=document.id)
            session.add(artifact)
        artifact.ocr_markdown = markdown or (
            "Selected text appears in markdown.\n"
            "This theorem statement is stored for retrieval."
        )
        artifact.ocr_blocks_json = canonical_ocr_payload("Selected text", index=3)
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_id="chunk-1",
                text="This theorem statement is stored for retrieval.",
                search_text="this theorem statement is stored for retrieval",
                source_offsets={"start": 0, "end": 41},
                markdown_start_offset=0,
                markdown_end_offset=41,
                markdown_start_line=1,
                markdown_end_line=2,
                page_indices_json=[0],
                pdf_regions_json=[
                    {
                        "page_index": 0,
                        "page_number": 1,
                        "bbox_2d": [0, 0, 50, 10],
                        "x0": 0,
                        "y0": 0,
                        "x1": 50,
                        "y1": 10,
                        "source": "ocr_block",
                        "confidence": None,
                    }
                ],
                line_regions_json=[],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()
