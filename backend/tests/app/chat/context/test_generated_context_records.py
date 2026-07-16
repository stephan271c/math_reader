from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.enums import ChatMessageRole
from app.chat.context.events.active_selections import (
    active_selections_from_generated_context_record,
)
from app.chat.context.events.mentioned_statements import (
    mentioned_statements_from_generated_context_record,
)
from app.chat.context.events.project_documents import (
    project_document_events_from_generated_context_record,
)
from app.chat.context.events.reading_position import (
    current_pdf_from_generated_context_record,
)
from app.chat.context.generated_records import (
    ActiveSelectionsGeneratedContext,
    GeneratedContextInvariantError,
    GeneratedContextRecord,
    MentionedStatementsGeneratedContext,
    ReadingPositionGeneratedContext,
    required_generated_context_record_from_message,
)
from app.chat.models import ChatMessage


def _valid_selection(document_id: str = "doc-1") -> dict[str, object]:
    return {
        "document_id": document_id,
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


def test_generated_context_record_ignores_metadata_only_identity() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>text</active_selections>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selections",
            "human_message_id": str(human_id),
            "selections": [
                {
                    "document_id": "doc-1",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "selected text",
                }
            ],
        },
        is_generated_context=False,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is None


def test_required_generated_context_record_rejects_non_generated_row() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>text</active_selections>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selections",
            "human_message_id": str(human_id),
            "selections": [_valid_selection()],
        },
        is_generated_context=False,
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="expected generated context row",
    ):
        required_generated_context_record_from_message(message)


def test_generated_context_record_reads_valid_reading_position() -> None:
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
    assert required_generated_context_record_from_message(message) == record
    assert isinstance(record, ReadingPositionGeneratedContext)
    assert record.event == "reading_position"
    assert record.human_message_id == human_id
    current_pdf = current_pdf_from_generated_context_record(record)
    assert current_pdf.name == "paper.pdf"
    assert current_pdf.document_id == "doc-1"
    assert current_pdf.page == page
    assert record.metadata_json == {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": page,
    }
    assert str(record.human_message_id) == str(human_id)
    record_from_message = GeneratedContextRecord.from_message(message)
    assert record_from_message is not None
    assert record_from_message.event == "reading_position"
    current_pdf_from_message = current_pdf_from_generated_context_record(
        record_from_message
    )
    assert current_pdf_from_message.name == "paper.pdf"
    assert current_pdf_from_message.document_id == "doc-1"
    assert current_pdf_from_message.page == page


def test_generated_context_record_reads_reading_position_with_null_page() -> None:
    human_id = uuid4()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current document: paper.pdf</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record, ReadingPositionGeneratedContext)
    assert record.current_pdf.name == "paper.pdf"
    assert record.current_pdf.document_id == "doc-1"
    assert record.current_pdf.page is None
    record_from_message = GeneratedContextRecord.from_message(message)
    assert record_from_message is not None
    assert current_pdf_from_generated_context_record(record_from_message).page is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"reading_position": "bad", "current_pdf_page": None},
        {
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": {
                "document_id": "doc-1",
                "page_index": True,
                "page_number": 3,
            },
        },
        {
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
        },
    ],
    ids=["non-object-reading-position", "boolean-page-index", "missing-page-key"],
)
def test_malformed_reading_position_payload_fails_record_boundary(
    metadata: dict[str, object],
) -> None:
    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(
            _generated_context_message(event="reading_position", metadata_json=metadata)
        )


def test_generated_context_record_rejects_payload_identity_keys() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>text</active_selections>",
        metadata_json={
            "generated_context": True,
            "context_event": "active_selections",
            "human_message_id": str(uuid4()),
            "selections": [_valid_selection()],
        },
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_wrong_role_generated_row() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.human,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [_valid_selection()]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="must use context role",
    ):
        GeneratedContextRecord.from_message(message)


@pytest.mark.parametrize("context_human_message_id", (None, "not-a-uuid"))
def test_generated_context_record_rejects_missing_or_invalid_human_id(
    context_human_message_id: object,
) -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [_valid_selection()]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=context_human_message_id,
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="invalid generated context human message id",
    ):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_rejects_non_object_metadata() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json=["not an object"],  # type: ignore[arg-type]
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(
        GeneratedContextInvariantError,
        match="metadata must be an object",
    ):
        GeneratedContextRecord.from_message(message)


def test_current_pdf_from_context_record_rejects_non_reading_position_events() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [_valid_selection()]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    with pytest.raises(
        GeneratedContextInvariantError,
        match="Expected reading_position",
    ):
        current_pdf_from_generated_context_record(record)


def test_generated_context_record_rejects_wrong_typed_accessor() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )
    record = GeneratedContextRecord.from_message(message)

    assert isinstance(record, ReadingPositionGeneratedContext)
    with pytest.raises(
        GeneratedContextInvariantError,
        match="Expected active_selections",
    ):
        active_selections_from_generated_context_record(record)


def test_generated_context_record_active_selections_returns_parsed_collection() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [_valid_selection()]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record, ActiveSelectionsGeneratedContext)
    assert active_selections_from_generated_context_record(record) == [
        {
            "document_id": "doc-1",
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


def test_generated_context_record_active_selections_rejects_malformed_collection() -> (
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
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_mentioned_statements_returns_parsed_statements() -> (
    None
):
    human_id = uuid4()
    document_id = str(uuid4())
    statement = _valid_mentioned_statement(document_id)
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>context</mentioned_statements>",
        metadata_json={"mentioned_statements": [statement]},
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert isinstance(record, MentionedStatementsGeneratedContext)
    assert record.event == "mentioned_statements"
    assert record.human_message_id == human_id
    expected_statement = {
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
    assert mentioned_statements_from_generated_context_record(record) == (
        expected_statement,
    )
    assert record.metadata_json == {"mentioned_statements": [expected_statement]}


def test_generated_context_record_rejects_malformed_payload_at_boundary() -> None:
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

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)


def test_generated_context_record_reads_project_document_event() -> None:
    human_id = uuid4()
    document_id = str(uuid4())
    event_metadata = _project_document_event_metadata(document_id)
    item = event_metadata["item"]
    snapshot = event_metadata["snapshot"]
    assert isinstance(item, dict)
    assert isinstance(snapshot, dict)
    item["status"] = "uploaded"
    snapshot["ocr_markdown_sha256"] = "ocr"
    snapshot["ocr_blocks_sha256"] = "blocks"
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_changed>doc</project_document_changed>",
        metadata_json={"project_document_events": [event_metadata]},
        is_generated_context=True,
        context_event="project_document_changed",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    events = project_document_events_from_generated_context_record(record)
    event = events[0]
    assert event is not None
    assert event.item["id"] == document_id
    assert event.item["status"] == "ocr_markdown_no_rag_chunks"
    assert event.snapshot.ocr_markdown_sha256 == "ocr"
    assert "has_ocr" not in event.snapshot.to_metadata()


def test_generated_context_record_reads_aggregated_project_document_events() -> None:
    human_id = uuid4()
    document_ids = [str(uuid4()), str(uuid4())]
    events_metadata = [
        _project_document_event_metadata(document_ids[0]),
        _project_document_event_metadata(document_ids[1]),
    ]
    for event_metadata, title in zip(
        events_metadata, ["First.pdf", "Second.pdf"], strict=True
    ):
        item = event_metadata["item"]
        snapshot = event_metadata["snapshot"]
        assert isinstance(item, dict)
        assert isinstance(snapshot, dict)
        item["title"] = title
        snapshot["title"] = title
    second_snapshot = events_metadata[1]["snapshot"]
    assert isinstance(second_snapshot, dict)
    second_snapshot["ocr_markdown_sha256"] = "ocr"
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>docs</project_document_added>",
        metadata_json={"project_document_events": events_metadata},
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    events = project_document_events_from_generated_context_record(record)
    assert [event.item["id"] for event in events] == document_ids
    assert [event.snapshot.id for event in events] == document_ids


def test_generated_context_record_rejects_historical_project_document_shapes() -> None:
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document": {"id": document_id, "title": "Paper.pdf"},
            "project_document_snapshot": {
                "id": document_id,
                "title": "Paper.pdf",
                "status": "uploaded",
            },
            "project_documents": [
                {"id": document_id, "title": "Paper.pdf"},
            ],
            "project_document_snapshots": [
                {
                    "id": document_id,
                    "title": "Paper.pdf",
                    "status": "uploaded",
                },
            ],
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    with pytest.raises(GeneratedContextInvariantError, match="metadata is malformed"):
        GeneratedContextRecord.from_message(message)
