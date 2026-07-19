from __future__ import annotations

from uuid import uuid4

import pytest

import app.db.models  # noqa: F401
from app.chat.context.generated_records import (
    GeneratedContextInvariantError,
    GeneratedContextRecord,
    generated_context_record_order_key,
    required_generated_context_record_from_message,
)
from app.chat.context.generated_snapshots import (
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage


def _message(event: str, metadata_json: dict[str, object]) -> ChatMessage:
    return ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content=f"<{event}>stored content</{event}>",
        metadata_json=metadata_json,
        is_generated_context=True,
        context_event=event,
        context_human_message_id=uuid4(),
    )


def _project_event_metadata(document_id: str) -> dict[str, object]:
    return {
        "snapshot": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "indexed",
            "checksum_sha256": "checksum",
            "source_pdf_sha256": "source",
            "ocr_markdown_sha256": "ocr",
            "ocr_blocks_sha256": "blocks",
        },
        "model_status": "fully_indexed",
    }


def test_record_exposes_reading_position_typed_facts() -> None:
    document_id = str(uuid4())
    message = _message(
        "reading_position",
        {
            "current_pdf": {
                "name": "Paper.pdf",
                "document_id": document_id,
                "page": {
                    "page_index": 2,
                    "markdown_window": None,
                },
            },
        },
    )

    record = required_generated_context_record_from_message(message)

    assert isinstance(record.snapshot, ReadingPositionContextSnapshot)
    assert record.snapshot.current_pdf.name == "Paper.pdf"
    assert record.snapshot.current_pdf.page is not None
    assert record.snapshot.current_pdf.page.page_number == 3


def test_record_preserves_project_event_payload_without_status_recomputation() -> None:
    document_id = str(uuid4())
    record = required_generated_context_record_from_message(
        _message(
            "project_document_changed",
            {"project_document_events": [_project_event_metadata(document_id)]},
        )
    )

    assert isinstance(record.snapshot, ProjectDocumentsContextSnapshot)
    assert record.snapshot.event == "project_document_changed"
    [event] = record.snapshot.project_document_events
    assert event.model_status == "fully_indexed"
    assert event.snapshot.status == "indexed"
    assert record.snapshot.to_metadata() == {
        "project_document_events": [_project_event_metadata(document_id)]
    }


def test_record_preserves_frozen_mentioned_statement_facts() -> None:
    document_id = str(uuid4())
    statement = {
        "statement_index": 7,
        "name": "Historical Theorem 7",
        "reference_names": ["Lemma 6"],
        "used_by_names": ["Corollary 8"],
        "markdown_start_line": 40,
        "markdown_end_line": 44,
        "proof_markdown_start_line": 46,
        "proof_markdown_end_line": 51,
    }
    record = required_generated_context_record_from_message(
        _message(
            "mentioned_statements",
            {
                "document_id": document_id,
                "document_title": "Historical title.pdf",
                "mentioned_statements": [statement],
            },
        )
    )

    assert isinstance(record.snapshot, MentionedStatementsContextSnapshot)
    assert record.snapshot.document_id == document_id
    assert record.snapshot.document_title == "Historical title.pdf"
    [hydrated] = record.snapshot.mentioned_statements
    assert hydrated.name == "Historical Theorem 7"
    assert hydrated.reference_names == ("Lemma 6",)
    assert hydrated.used_by_names == ("Corollary 8",)
    assert hydrated.to_metadata() == statement


def test_record_order_uses_derived_snapshot_discriminator() -> None:
    human_id = uuid4()
    reading = required_generated_context_record_from_message(
        ChatMessage(
            id=uuid4(),
            thread_id=uuid4(),
            role=ChatMessageRole.context,
            content="reading",
            metadata_json={
                "current_pdf": {
                    "name": "Paper.pdf",
                    "document_id": "doc-1",
                    "page": None,
                },
            },
            is_generated_context=True,
            context_event="reading_position",
            context_human_message_id=human_id,
        )
    )
    mentioned = required_generated_context_record_from_message(
        _message(
            "mentioned_statements",
            {
                "document_id": "doc-1",
                "document_title": "Paper.pdf",
                "mentioned_statements": [
                    {
                        "statement_index": 1,
                        "name": "Theorem 1",
                        "reference_names": [],
                        "used_by_names": [],
                        "markdown_start_line": None,
                        "markdown_end_line": None,
                        "proof_markdown_start_line": None,
                        "proof_markdown_end_line": None,
                    }
                ],
            },
        )
    )

    assert generated_context_record_order_key(
        reading,
        message_id="a",
    ) < generated_context_record_order_key(mentioned, message_id="b")


def test_non_generated_rows_are_not_projected() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="ordinary context",
        metadata_json=None,
        is_generated_context=False,
    )

    assert GeneratedContextRecord.from_message(message) is None
    with pytest.raises(GeneratedContextInvariantError, match="expected"):
        required_generated_context_record_from_message(message)
