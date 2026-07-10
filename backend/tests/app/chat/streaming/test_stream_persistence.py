from __future__ import annotations

from uuid import uuid4

from app.chat.streaming.persistence import (
    _assistant_metadata,
    citation_context_from_chat_context,
    stream_message_metadata,
)
from tests.app.chat_agent_helpers import _pdf_chat_context


def test_assistant_metadata_includes_ui_parts_citations_and_empty_marker() -> None:
    ui_parts = [{"type": "step-start"}]

    assert _assistant_metadata(
        emitted_text="Answer",
        persisted_ui_parts=ui_parts,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "ui_parts": ui_parts,
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }
    assert _assistant_metadata(emitted_text="", persisted_ui_parts=[]) == {
        "empty_response": True
    }
    assert _assistant_metadata(emitted_text="Answer", persisted_ui_parts=[]) is None


def test_citation_context_from_chat_context_uses_current_pdf_document_id() -> None:
    assert citation_context_from_chat_context(
        _pdf_chat_context(
            project_id=str(uuid4()),
            current_pdf_document_id="  doc-active  ",
        )
    ) == {"current_pdf_document_id": "doc-active"}
    assert (
        citation_context_from_chat_context(
            _pdf_chat_context(
                project_id=str(uuid4()),
                current_pdf_document_id="   ",
            )
        )
        is None
    )
    assert (
        citation_context_from_chat_context(_pdf_chat_context(project_id=str(uuid4())))
        is None
    )


def test_stream_message_metadata_includes_backend_id_and_optional_citation() -> None:
    assistant_message_id = uuid4()

    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context=None,
    ) == {"backend_message_id": str(assistant_message_id)}
    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "backend_message_id": str(assistant_message_id),
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }
