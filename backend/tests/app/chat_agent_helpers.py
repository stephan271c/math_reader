from __future__ import annotations

from uuid import UUID, uuid4

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.runnables import Runnable
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.chat.agent.project_scope import ProjectScope
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import PdfChatContext
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.embeddings import embed_query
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
    selection: SelectionInput | None = None,
    agent_model: str | None = None,
    agent_api_key: str | None = None,
    agent_provider: str | None = None,
    agent_base_url: str | None = None,
    current_pdf_name: str | None = None,
    current_pdf_document_id: str | None = None,
    observability_request_id: str | None = "req_pdf_chat_test",
    observability_thread_id: str | None | object = _DEFAULT_OBSERVABILITY_UUID,
    observability_chat_message_id: str | None | object = _DEFAULT_OBSERVABILITY_UUID,
    observability_chat_turn_id: str | None | object = _DEFAULT_OBSERVABILITY_UUID,
    omit_observability_keys: set[str] | None = None,
) -> PdfChatContext:
    context: PdfChatContext = {
        "project_id": project_id,
        "selection": selection,
        "currentPdfName": current_pdf_name,
        "currentPdfDocumentId": current_pdf_document_id,
        "agentModel": agent_model,
        "agentApiKey": agent_api_key,
        "agentProvider": agent_provider,
        "agentBaseUrl": agent_base_url,
    }
    omitted_keys = omit_observability_keys or set()
    observability_values = {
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
    for key, value in observability_values.items():
        if key not in omitted_keys:
            context[key] = value  # type: ignore[literal-required]
    return context


def _observability_uuid_or_default(value: str | None | object) -> str | None:
    if value is _DEFAULT_OBSERVABILITY_UUID:
        return str(uuid4())
    return value  # type: ignore[return-value]


def _project_scope(project_id: str) -> ProjectScope:
    return ProjectScope(project_id=UUID(project_id))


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
                embedding=embed_query(
                    "This theorem statement is stored for retrieval."
                ),
            )
        )
        await session.commit()
