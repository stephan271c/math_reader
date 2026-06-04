from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.enums import ChatMessageRole
from app.chat.context.generated import (
    build_turn_generated_context,
    draft_from_persisted_context_message,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import (
    active_selection_context_metadata,
    coerce_current_pdf_page_context,
    generated_context_metadata_from_persisted,
    mentioned_statements_context_metadata,
    project_document_events_context_metadata,
    reading_position_context_metadata,
)
from app.chat.context.generated_records import (
    GeneratedContextRecord,
    context_event,
    current_pdf_page_from_context_message,
    current_pdf_record_from_context_message,
    generated_context_human_message_id,
    generated_context_record_sort_key,
    is_generated_context_message,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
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


def test_generated_context_metadata_builders_emit_canonical_payloads() -> None:
    document_id = str(uuid4())
    selection = {
        "document_id": document_id,
        "pages": [{"page_index": 0, "rects": []}],
        "text": "selected text",
    }
    page = {
        "document_id": document_id,
        "page_index": 1,
        "page_number": 2,
        "confidence": "high",
    }
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": "ocr",
            "ocr_blocks_sha256": None,
        },
    )
    statement = {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "statement_index": 1,
        "name": "Theorem 1",
        "reference_names": [],
        "used_by_names": [],
        "markdown_start_line": 1,
        "markdown_end_line": 2,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
    }

    assert active_selection_context_metadata(selection) == {"selection": selection}
    assert reading_position_context_metadata(
        current_pdf_name="Paper.pdf",
        document_id=document_id,
        page=page,
    ) == {
        "reading_position": {
            "current_pdf_name": "Paper.pdf",
            "document_id": document_id,
        },
        "current_pdf_page": page,
    }
    assert project_document_events_context_metadata([event]) == {
        "project_document_events": [event.to_metadata()]
    }
    assert mentioned_statements_context_metadata([statement]) == {
        "mentioned_statements": [statement]
    }


def test_project_document_context_event_metadata_does_not_alias_payloads() -> None:
    document_id = str(uuid4())
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        },
    )

    metadata = event.to_metadata()
    metadata["item"]["title"] = "mutated"
    metadata["snapshot"]["checksum_sha256"] = "mutated"

    assert event.item["title"] == "Paper.pdf"
    assert event.snapshot["checksum_sha256"] is None


def test_build_turn_generated_context_writes_project_document_events() -> None:
    document_id = str(uuid4())
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "checksum_sha256": None,
            "source_pdf_sha256": None,
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
        },
    )

    drafts = build_turn_generated_context(
        selection=None,
        current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
        project_documents_added=[event],
    )

    assert len(drafts) == 1
    assert drafts[0].metadata_json == {"project_document_events": [event.to_metadata()]}


def test_build_turn_generated_context_skips_empty_project_document_events() -> None:
    drafts = build_turn_generated_context(
        selection=None,
        current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
        project_documents_added=[],
        project_documents_changed=[],
    )

    assert all(
        draft.event not in {"project_document_added", "project_document_changed"}
        for draft in drafts
    )


def test_current_pdf_page_coercion_rejects_boolean_integers() -> None:
    assert (
        coerce_current_pdf_page_context(
            {
                "document_id": "doc-1",
                "page_index": True,
                "page_number": 2,
            }
        )
        is None
    )

    assert coerce_current_pdf_page_context(
        {
            "document_id": "doc-1",
            "page_index": 1,
            "page_number": 2,
            "markdown_start_line": False,
            "markdown_end_line": 12,
        }
    ) == {
        "document_id": "doc-1",
        "page_index": 1,
        "page_number": 2,
        "markdown_end_line": 12,
    }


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
    assert record.to_generated_context_metadata() == {
        "reading_position": {
            "current_pdf_name": "paper.pdf",
            "document_id": "doc-1",
        },
        "current_pdf_page": page,
    }
    assert generated_context_human_message_id(message) == str(human_id)
    assert is_generated_context_message(message) is True
    assert context_event(message) == "reading_position"
    assert current_pdf_page_from_context_message(message) == page
    current_pdf_from_message = current_pdf_record_from_context_message(message)
    assert current_pdf_from_message is not None
    assert current_pdf_from_message.name == "paper.pdf"
    assert current_pdf_from_message.document_id == "doc-1"
    assert current_pdf_from_message.page == page


def test_generated_context_record_sort_key_uses_event_order() -> None:
    thread_id = uuid4()
    human_id = uuid4()
    reading_position = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<reading_position>Current visible page: 3</reading_position>",
        metadata_json={
            "reading_position": {
                "current_pdf_name": "paper.pdf",
                "document_id": "doc-1",
            },
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )
    active_selection = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": {"text": "selected"}},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_id,
    )

    assert generated_context_record_sort_key(reading_position) < (
        generated_context_record_sort_key(active_selection)
    )


def test_current_pdf_page_from_context_message_ignores_non_reading_position_events() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={
            "selection": _valid_selection(),
            "current_pdf_page": {
                "document_id": "doc-1",
                "page_index": 1,
                "page_number": 2,
            },
        },
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    assert current_pdf_page_from_context_message(message) is None


def test_draft_from_persisted_context_message_reconstructs_context_draft() -> None:
    human_id = uuid4()
    selection = _valid_selection()
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={
            "generated_context": False,
            "context_event": "reading_position",
            "human_message_id": str(uuid4()),
            "selection": selection,
        },
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=human_id,
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.event == "active_selection"
    assert draft.content == "<active_selection>selected</active_selection>"
    assert draft.metadata_json == {
        "selection": {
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
    }


def test_draft_from_persisted_context_message_rejects_malformed_active_selection_metadata() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": {"text": "selected"}},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    assert draft_from_persisted_context_message(message) is None


def test_generated_context_record_active_selection_returns_parsed_selection() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": _valid_selection()},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.active_selection() == {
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


def test_generated_context_record_active_selection_rejects_malformed_selection() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<active_selection>selected</active_selection>",
        metadata_json={"selection": {"text": "selected"}},
        is_generated_context=True,
        context_event="active_selection",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.active_selection() is None


def test_generated_context_metadata_from_persisted_validates_active_selection() -> None:
    metadata = {
        "generated_context": True,
        "context_event": "active_selection",
        "selection": {
            **_valid_selection(),
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "references": [2],
                    "reference_names": ["Lemma 1"],
                    "coverage": 0.75,
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 5},
                "expanded_offsets": {"start": None, "end": 8},
                "threshold": 0.5,
                "expanded_statement_indices": [1, 2],
                "expanded_statement_names": ["Theorem 1"],
            },
            "debug_metrics": {"selected_line_count": 2},
        },
    }

    parsed = generated_context_metadata_from_persisted("active_selection", metadata)

    assert parsed == {
        "selection": {
            "document_id": "doc-1",
            "document_title": "Paper.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1.0, "y0": 2.5, "x1": 3.0, "y1": 4.0}],
                }
            ],
            "text": "selected text",
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "references": [2],
                    "reference_names": ["Lemma 1"],
                    "coverage": 0.75,
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 5},
                "expanded_offsets": {"start": None, "end": 8},
                "threshold": 0.5,
                "expanded_statement_indices": [1, 2],
                "expanded_statement_names": ["Theorem 1"],
            },
            "debug_metrics": {"selected_line_count": 2},
        }
    }
    assert parsed is not metadata
    assert parsed is not None
    assert parsed["selection"] is not metadata["selection"]


def test_generated_context_metadata_from_persisted_rejects_boolean_selection_numbers() -> (
    None
):
    assert (
        generated_context_metadata_from_persisted(
            "active_selection",
            {
                "selection": {
                    "document_id": "doc-1",
                    "pages": [{"page_index": True, "rects": []}],
                    "text": "selected text",
                }
            },
        )
        is None
    )
    assert (
        generated_context_metadata_from_persisted(
            "active_selection",
            {
                "selection": {
                    "document_id": "doc-1",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": False, "y0": 0, "x1": 1, "y1": 1}],
                        }
                    ],
                    "text": "selected text",
                }
            },
        )
        is None
    )
    assert (
        generated_context_metadata_from_persisted(
            "active_selection",
            {
                "selection": {
                    **_valid_selection(),
                    "statements": [{"statement_index": True, "name": "Bad"}],
                }
            },
        )
        is None
    )
    assert (
        generated_context_metadata_from_persisted(
            "active_selection",
            {
                "selection": {
                    **_valid_selection(),
                    "selection_expansion": {
                        "original_offsets": {"start": 0, "end": 1},
                        "expanded_offsets": {"start": 0, "end": 2},
                        "threshold": 0.5,
                        "expanded_statement_indices": [False],
                    },
                }
            },
        )
        is None
    )


def test_draft_from_persisted_context_message_ignores_unknown_events() -> None:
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

    assert draft_from_persisted_context_message(message) is None


def test_draft_from_persisted_context_message_rejects_malformed_reading_position_metadata() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<reading_position>bad</reading_position>",
        metadata_json={"reading_position": "bad"},
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=uuid4(),
    )

    assert draft_from_persisted_context_message(message) is None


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
    "event",
    ["project_document_added", "project_document_changed"],
)
def test_generated_context_metadata_rejects_empty_project_document_events(
    event: str,
) -> None:
    assert (
        generated_context_metadata_from_persisted(
            event,
            {"project_document_events": []},
        )
        is None
    )


def test_empty_project_document_events_fail_persisted_draft_reconstruction() -> None:
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added></project_document_added>",
        metadata_json={"project_document_events": []},
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert draft_from_persisted_context_message(message) is None
    assert record is not None
    assert record.to_generated_context_metadata() is None
    assert record.project_document_events() == ()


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

    parsed = generated_context_metadata_from_persisted(event, metadata)
    draft = draft_from_persisted_context_message(message)

    assert parsed == metadata
    assert draft is not None
    assert draft.event == event
    assert draft.metadata_json == metadata


def test_draft_from_persisted_context_message_rejects_malformed_project_document_event() -> (
    None
):
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document_events": [
                {
                    "item": {"id": str(uuid4()), "title": "Bad.pdf"},
                    "snapshot": {"id": str(uuid4()), "title": "Bad.pdf"},
                }
            ]
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    assert draft_from_persisted_context_message(message) is None


def test_draft_from_persisted_context_message_filters_mentioned_statement_items() -> (
    None
):
    document_id = str(uuid4())
    statement = {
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
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<mentioned_statements>Theorem 1</mentioned_statements>",
        metadata_json={"mentioned_statements": [statement, {"name": "bad"}]},
        is_generated_context=True,
        context_event="mentioned_statements",
        context_human_message_id=uuid4(),
    )

    draft = draft_from_persisted_context_message(message)

    assert draft is not None
    assert draft.metadata_json == {"mentioned_statements": [statement]}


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
            "project_document_events": [
                {
                    "item": {
                        "id": document_id,
                        "title": "Paper.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": document_id,
                        "title": "Paper.pdf",
                        "status": "uploaded",
                        "checksum_sha256": None,
                        "source_pdf_sha256": None,
                        "ocr_markdown_sha256": "ocr",
                        "ocr_blocks_sha256": "blocks",
                    },
                }
            ],
        },
        is_generated_context=True,
        context_event="project_document_changed",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    event = record.project_document_event()
    assert event is not None
    assert event.item["id"] == document_id
    assert event.item["status"] == "ocr_markdown_no_rag_chunks"
    assert event.snapshot["ocr_markdown_sha256"] == "ocr"
    assert "has_ocr" not in event.snapshot


def test_generated_context_record_reads_aggregated_project_document_events() -> None:
    human_id = uuid4()
    document_ids = [str(uuid4()), str(uuid4())]
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>docs</project_document_added>",
        metadata_json={
            "project_document_events": [
                {
                    "item": {
                        "id": document_ids[0],
                        "title": "First.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": document_ids[0],
                        "title": "First.pdf",
                        "status": "uploaded",
                        "checksum_sha256": None,
                        "source_pdf_sha256": None,
                        "ocr_markdown_sha256": None,
                        "ocr_blocks_sha256": None,
                    },
                },
                {
                    "item": {
                        "id": document_ids[1],
                        "title": "Second.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": document_ids[1],
                        "title": "Second.pdf",
                        "status": "uploaded",
                        "checksum_sha256": None,
                        "source_pdf_sha256": None,
                        "ocr_markdown_sha256": "ocr",
                        "ocr_blocks_sha256": None,
                    },
                },
            ],
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=human_id,
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    events = record.project_document_events()
    assert [event.item["id"] for event in events] == document_ids
    assert [
        snapshot["id"] for snapshot in record.project_document_snapshots()
    ] == document_ids
    assert record.project_document_event() == events[0]
    assert record.project_document_snapshot() == events[0].snapshot


def test_generated_context_metadata_rejects_partial_project_document_snapshot() -> None:
    document_id = str(uuid4())
    event = _project_document_event_metadata(document_id)
    snapshot = event["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot.pop("ocr_blocks_sha256")

    assert (
        generated_context_metadata_from_persisted(
            "project_document_added",
            {"project_document_events": [event]},
        )
        is None
    )


def test_generated_context_metadata_rejects_missing_project_document_is_current() -> (
    None
):
    document_id = str(uuid4())
    event = _project_document_event_metadata(document_id)
    item = event["item"]
    assert isinstance(item, dict)
    item.pop("is_current")

    assert (
        generated_context_metadata_from_persisted(
            "project_document_added",
            {"project_document_events": [event]},
        )
        is None
    )


def test_generated_context_metadata_rejects_non_bool_project_document_is_current() -> (
    None
):
    document_id = str(uuid4())
    event = _project_document_event_metadata(document_id)
    item = event["item"]
    assert isinstance(item, dict)
    item["is_current"] = "false"

    assert (
        generated_context_metadata_from_persisted(
            "project_document_added",
            {"project_document_events": [event]},
        )
        is None
    )


def test_generated_context_metadata_rejects_non_string_project_document_digest() -> (
    None
):
    document_id = str(uuid4())
    event = _project_document_event_metadata(document_id)
    snapshot = event["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot["checksum_sha256"] = False

    assert (
        generated_context_metadata_from_persisted(
            "project_document_added",
            {"project_document_events": [event]},
        )
        is None
    )


def test_generated_context_record_ignores_historical_project_document_shapes() -> None:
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

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.project_document_events() == ()
    assert record.project_document_snapshots() == ()


def test_generated_context_record_rejects_malformed_canonical_project_document_payloads() -> (
    None
):
    document_id = str(uuid4())
    message = ChatMessage(
        id=uuid4(),
        thread_id=uuid4(),
        role=ChatMessageRole.context,
        content="<project_document_added>doc</project_document_added>",
        metadata_json={
            "project_document_events": [
                {
                    "item": {
                        "id": document_id,
                        "title": "Paper.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": document_id,
                        "title": "Paper.pdf",
                        "status": "uploaded",
                    },
                },
                {
                    "item": {"id": str(uuid4()), "status": "uploaded"},
                    "snapshot": {
                        "id": str(uuid4()),
                        "title": "Missing item fields.pdf",
                        "status": "uploaded",
                    },
                },
                {
                    "item": {
                        "id": str(uuid4()),
                        "title": "Missing item status.pdf",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": str(uuid4()),
                        "title": "Missing item status.pdf",
                        "status": "uploaded",
                    },
                },
                {
                    "item": {
                        "id": str(uuid4()),
                        "title": "Bad item status.pdf",
                        "status": False,
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": str(uuid4()),
                        "title": "Bad item status.pdf",
                        "status": "uploaded",
                    },
                },
                {
                    "item": {
                        "id": str(uuid4()),
                        "title": "Missing snapshot title.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": str(uuid4()),
                        "status": "uploaded",
                    },
                },
                {
                    "item": {
                        "id": str(uuid4()),
                        "title": "Missing snapshot status.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": str(uuid4()),
                        "title": "Missing snapshot status.pdf",
                    },
                },
                {
                    "item": {
                        "id": str(uuid4()),
                        "title": "Bad digest.pdf",
                        "status": "uploaded",
                        "is_current": False,
                    },
                    "snapshot": {
                        "id": str(uuid4()),
                        "title": "Bad digest.pdf",
                        "status": "uploaded",
                        "checksum_sha256": False,
                    },
                },
                {"item": {"id": str(uuid4())}, "snapshot": "bad"},
            ]
        },
        is_generated_context=True,
        context_event="project_document_added",
        context_human_message_id=uuid4(),
    )

    record = GeneratedContextRecord.from_message(message)

    assert record is not None
    assert record.project_document_events() == ()
