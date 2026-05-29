from __future__ import annotations

from uuid import uuid4

from app.chat.enums import ChatMessageRole
from app.chat.generated_context_records import GeneratedContextRecord
from app.chat.models import ChatMessage


def test_generated_context_record_ignores_metadata_only_identity() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>text</active_selection>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selection",
            "human_message_id": str(human_id),
            "selection": {
                "document_id": "doc-1",
                "pages": [{"page_index": 0, "rects": []}],
                "text": "selected text",
            },
        },
        is_generated_context=False,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is None


def test_generated_context_record_uses_projected_identity_with_payload_metadata() -> (
    None
):
    human_id = uuid4()
    page = {
        "document_id": "doc-1",
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 10,
        "markdown_end_line": 12,
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "generated_context": False,
            "context_event": "active_selection",
            "human_message_id": str(uuid4()),
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": page,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.event == "reading_position"
    assert record.human_message_id == human_id
    assert record.current_pdf_page() == page
    current_pdf = record.current_pdf()
    assert current_pdf is not None
    assert current_pdf.name == "paper.pdf"
    assert current_pdf.document_id == "doc-1"
    assert current_pdf.page == page
    assert record.to_message_metadata() == {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": page,
    }


def test_generated_context_record_ignores_malformed_payload_helpers() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>bad</reading_position>",
        metadata_json={
            "reading_position": "bad",
            "current_pdf_page": {
                "document_id": "doc-1",
                "page_index": "not-an-int",
                "page_number": 3,
            },
            "project_document": "bad",
            "project_document_snapshot": "bad",
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.current_pdf() is None
    assert record.current_pdf_page() is None
    assert record.project_document_event() is None


def test_generated_context_record_reads_project_document_event() -> None:
    human_id = uuid4()
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_changed>doc</project_document_changed>",
        metadata_json={
            "project_document": {
                "id": document_id,
                "title": "Paper.pdf",
                "status": "ocr_ready",
                "has_ocr": True,
            },
            "project_document_snapshot": {
                "id": document_id,
                "title": "Paper.pdf",
                "status": "ocr_ready",
                "has_ocr": True,
                "checksum_sha256": None,
                "source_pdf_sha256": None,
                "ocr_markdown_sha256": "ocr",
                "ocr_blocks_sha256": "blocks",
            },
        },
        is_generated_context=True,
        context_event="project_document_changed",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    event = record.project_document_event()
    assert event is not None
    assert event["item"]["id"] == document_id
    assert event["item"]["status"] == "ocr_markdown_no_rag_chunks"
    assert event["snapshot"]["ocr_markdown_sha256"] == "ocr"
