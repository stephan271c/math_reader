from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.enums import ChatMessageRole
from app.chat.context.generated import draft_from_persisted_context_message
from app.chat.context.events.project_documents import (
    parse_project_document_events_context_metadata,
)
from app.chat.context.generated_records import (
    GeneratedContextInvariantError,
    GeneratedContextRecord,
)
from app.chat.models import ChatMessage


def _valid_selection(document_id: str | None = None) -> dict[str, object]:
    return {
        "document_id": document_id or str(uuid4()),
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2.5, "x1": 3, "y1": 4}],
            }
        ],
        "text": "selected text",
    }


def _valid_mentioned_statement(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": ["Lemma 1"],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }


def _project_document_event_metadata(document_id: str) -> dict[str, object]:
    return {
        "item": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        },
        "snapshot": {
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        },
    }


def _generated_context_message(
    *,
    event: str,
    metadata_json: object,
    content: str | None = None,
) -> ChatMessage:
    return ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content=content or f"<{event}>context</{event}>",
        metadata_json=metadata_json,  # type: ignore[arg-type]
        is_generated_context=True,
        context_event=event,
        context_human_message_id=uuid4(),
    )


def test_draft_from_persisted_context_message_reconstructs_context_draft() -> None:
    human_id = uuid4()
    document_id = str(uuid4())
    selection = _valid_selection(document_id)
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [selection]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=human_id,
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "active_selections"
    assert draft.content == "<active_selections>selected</active_selections>"
    assert draft.metadata_json == {
        "selections": [
            {
                "document_id": document_id,
                "document_title": "Paper.pdf",
                "pages": [
                    {
                        "page_index": 0,
                        "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
                    }
                ],
                "text": "selected text",
            }
        ]
    }


def test_draft_from_persisted_context_message_rejects_malformed_active_selections_metadata() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [{"text": "selected"}]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)


def test_draft_from_persisted_context_message_rejects_unknown_events() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<unknown>ignored</unknown>",
        metadata_json={},
        is_generated_context=True,
        context_event="unknown",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="unknown"):
        draft_from_persisted_context_message(message)


def test_draft_from_persisted_context_message_reconstructs_reading_position() -> None:
    document_id = str(uuid4())
    page = {
        "document_id": document_id,
        "page_index": 2,
        "page_number": 3,
        "markdown_start_line": 10,
        "confidence": "high",
    }
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "Paper.pdf",
                "document_id": document_id,
            },
            "current_pdf_page": page,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "reading_position"
    assert draft.metadata_json == {
        "reading_position": {
            "current_pdf_name": "Paper.pdf",
            "document_id": document_id,
        },
        "current_pdf_page": page,
    }


def test_draft_from_persisted_context_message_reconstructs_project_document_event() -> (
    None
):
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document_events": [_project_document_event_metadata(document_id)]
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "project_document_added"
    assert draft.metadata_json == {
        "project_document_events": [_project_document_event_metadata(document_id)]
    }


@pytest.mark.parametrize(
    ("event", "document_count"),
    [
        ("project_document_added", 1),
        ("project_document_changed", 1),
        ("project_document_added", 2),
        ("project_document_changed", 2),
    ],
)
def test_non_empty_project_document_events_parse_and_reconstruct(
    event: str,
    document_count: int,
) -> None:
    events = [
        _project_document_event_metadata(str(uuid4()))
        for _index in range(document_count)
    ]
    metadata = {"project_document_events": events}
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content=f"<{event}>docs</{event}>",
        metadata_json=metadata,
        is_generated_context=True,
        context_event=event,
        context_human_message_id=uuid4(),
    )

    parsed = parse_project_document_events_context_metadata(metadata)
    draft = draft_from_persisted_context_message(message)

    assert parsed == metadata
    assert draft is not None
    assert draft.event == event
    assert draft.metadata_json == metadata


def test_draft_from_persisted_context_message_rejects_malformed_project_document_event() -> (
    None
):
    event_metadata = _project_document_event_metadata(str(uuid4()))
    snapshot = event_metadata["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot.pop("ocr_blocks_sha256")

    message = _generated_context_message(
        event="project_document_added",
        metadata_json={"project_document_events": [event_metadata]},
        content="<project_document_added>doc</project_document_added>",
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_malformed_mentioned_statements_payload_fails_persisted_boundary() -> None:
    metadata = {
        "mentioned_statements": [
            _valid_mentioned_statement(str(uuid4())),
            {"name": "missing required fields"},
        ]
    }
    message = _generated_context_message(
        event="mentioned_statements",
        metadata_json=metadata,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        draft_from_persisted_context_message(message)
