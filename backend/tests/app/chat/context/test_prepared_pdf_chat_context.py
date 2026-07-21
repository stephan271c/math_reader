from __future__ import annotations

from uuid import uuid4

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import (
    PdfChatContextBaseline,
    PreparedPdfChatContext,
    project_pdf_chat_context,
)
from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
from app.projects.snapshots import ProjectDocumentSnapshot
from tests.app.chat_selection_helpers import admitted_chat_selection


def test_prepared_pdf_chat_context_retains_typed_immutable_values() -> None:
    project_id = uuid4()
    document_id = uuid4()
    selection = admitted_chat_selection(
        {
            "document_id": str(document_id),
            "text": "first",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        }
    )
    caller_selections = [selection]
    current_pdf = CurrentPdfContext(name="Paper.pdf", document_id=str(document_id))
    document = ProjectDocumentSnapshot(
        id=str(document_id),
        title="Paper.pdf",
        status="uploaded",
        checksum_sha256=None,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )
    baseline = PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=(document,),
        initial_current_pdf=current_pdf,
    )
    runtime_override = AgentRuntimeOverride(
        route=AgentRouteOverride(
            model="test-model",
            provider="test-provider",
            base_url="https://provider.test/v1",
        ),
        api_key="secret",
        reasoning_effort="high",
    )

    context = PreparedPdfChatContext(
        project_id=project_id,
        selections=caller_selections,
        current_pdf=current_pdf,
        baseline=baseline,
        agent_runtime_override=runtime_override,
    )
    caller_selections.clear()

    assert context.project_id is project_id
    assert context.selections == (selection,)
    assert context.current_pdf is current_pdf
    assert context.baseline is baseline
    assert context.agent_runtime_override is runtime_override


def test_projector_preserves_exact_langgraph_payload_shape() -> None:
    project_id = uuid4()
    document_id = uuid4()
    selection = admitted_chat_selection(
        {
            "document_id": str(document_id),
            "text": "selected",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        }
    )
    current_pdf = CurrentPdfContext(name="Paper.pdf", document_id=str(document_id))
    baseline = PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=(),
        initial_current_pdf=current_pdf,
    )
    runtime_override = AgentRuntimeOverride(reasoning_effort="medium")
    context = PreparedPdfChatContext(
        project_id=project_id,
        selections=(selection,),
        current_pdf=current_pdf,
        baseline=baseline,
        agent_runtime_override=runtime_override,
    )

    payload = project_pdf_chat_context(context)

    assert payload == {
        "project_id": str(project_id),
        "selections": [selection],
        "currentPdf": current_pdf.to_metadata(),
        "contextBaseline": baseline.to_metadata(),
        "agentRuntimeOverride": runtime_override,
    }
    assert tuple(payload) == (
        "project_id",
        "selections",
        "currentPdf",
        "contextBaseline",
        "agentRuntimeOverride",
    )
