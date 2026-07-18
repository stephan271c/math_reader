from __future__ import annotations

from uuid import uuid4

import pytest

import app.chat.context.events.registry as registry
from app.chat.enums import ChatMessageRole
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
    context_event_order,
    generated_context_event_definition,
    generated_context_event_definitions,
    is_context_event,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import (
    active_selections_context_metadata,
    mentioned_statements_context_metadata,
    project_document_events_context_metadata,
    reading_position_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.generated_records import (
    GeneratedContextRecord,
    generated_context_record_order_key,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.models import ChatMessage
from app.chat.schemas import ActiveSelectionRequest
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import (
    mentioned_statement_contexts_to_metadata,
)


def _valid_selection(document_id: str | None = None) -> ChatSelectionSnapshot:
    return ActiveSelectionRequest.model_validate(
        {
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
    ).to_chat_selection_snapshot()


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


def _project_document_snapshot(
    document_id: str,
    *,
    title: str = "Paper.pdf",
    status: str = "uploaded",
    checksum_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
) -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id=document_id,
        title=title,
        status=status,
        checksum_sha256=checksum_sha256,
        source_pdf_sha256=source_pdf_sha256,
        ocr_markdown_sha256=ocr_markdown_sha256,
        ocr_blocks_sha256=ocr_blocks_sha256,
    )


def test_generated_context_event_registry_declares_canonical_order() -> None:
    definitions = generated_context_event_definitions()

    assert [definition.event for definition in definitions] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selections",
    ]
    assert [definition.order for definition in definitions] == [0, 1, 2, 3, 4]
    assert context_event_order("reading_position") == 2
    assert context_event_order("unknown") == 100
    assert context_event_order(None) == 100
    assert is_context_event("active_selections") is True
    assert is_context_event("unknown") is False
    assert generated_context_event_definition("active_selections") is not None
    assert generated_context_event_definition("unknown") is None


def test_build_generated_context_drafts_returns_registry_ordered_drafts() -> None:
    document_id = str(uuid4())
    added_event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Added.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(document_id),
    )
    changed_event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Changed.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(
            document_id,
            ocr_markdown_sha256="ocr",
        ),
    )
    mentioned_statement = {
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

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[_valid_selection(document_id)],
            current_pdf=CurrentPdfContext(
                name="Paper.pdf",
                document_id=document_id,
                page={
                    "document_id": document_id,
                    "page_index": 0,
                    "page_number": 1,
                },
            ),
            include_reading_position=True,
            project_documents_added=[added_event],
            project_documents_changed=[changed_event],
            mentioned_statements=[mentioned_statement],
        )
    )

    assert [draft.event for draft in drafts] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selections",
    ]


def test_build_generated_context_drafts_rejects_mismatched_registry_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    definition = registry.generated_context_event_definition("active_selections")
    assert definition is not None
    monkeypatch.setattr(
        registry,
        "generated_context_event_definitions",
        lambda: (
            registry.GeneratedContextEventDefinition(
                event="active_selections",
                order=definition.order,
                record_parser=definition.record_parser,
                build_draft=lambda _inputs: GeneratedContextMessageDraft(
                    event="reading_position",
                    content="mismatch",
                    metadata_json={},
                ),
            ),
        ),
    )

    with pytest.raises(RuntimeError, match="active_selections"):
        build_generated_context_drafts(
            GeneratedContextBuildInputs(
                selections=[],
                current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            )
        )


def test_generated_context_metadata_builders_emit_canonical_payloads() -> None:
    document_id = str(uuid4())
    selection = ActiveSelectionRequest.model_validate(
        {
            "document_id": document_id,
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
            "text": "selected text",
        }
    ).to_chat_selection_snapshot()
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
        snapshot=_project_document_snapshot(
            document_id,
            ocr_markdown_sha256="ocr",
        ),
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

    assert active_selections_context_metadata([selection]) == {
        "selections": [selection.to_metadata()]
    }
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
    mentioned_statement_metadata = mentioned_statements_context_metadata([statement])
    assert mentioned_statement_metadata == {"mentioned_statements": [statement]}
    assert mentioned_statement_metadata["mentioned_statements"][0] is not statement

    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statements_context_metadata([{**statement, "unexpected": "value"}])


def test_mentioned_statement_metadata_serializers_reject_empty_sequences() -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statement_contexts_to_metadata([])

    with pytest.raises(ValueError, match="non-canonical"):
        mentioned_statements_context_metadata([])


def test_build_generated_context_drafts_writes_project_document_events() -> None:
    document_id = str(uuid4())
    event = ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "uploaded",
            "is_current": False,
        },
        snapshot=_project_document_snapshot(document_id),
    )

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            project_documents_added=[event],
        )
    )

    assert len(drafts) == 1
    assert drafts[0].metadata_json == {"project_document_events": [event.to_metadata()]}


def test_build_generated_context_drafts_skips_empty_project_document_events() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            project_documents_added=[],
            project_documents_changed=[],
        )
    )

    assert all(
        draft.event not in {"project_document_added", "project_document_changed"}
        for draft in drafts
    )


def test_build_generated_context_drafts_skips_empty_mentioned_statements() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=[],
            current_pdf=CurrentPdfContext(name=None, document_id=None, page=None),
            mentioned_statements=[],
        )
    )

    assert all(draft.event != "mentioned_statements" for draft in drafts)


def test_generated_context_record_order_key_uses_event_order() -> None:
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
            "current_pdf_page": None,
        },
        is_generated_context=True,
        context_event="reading_position",
        context_human_message_id=human_id,
    )
    active_selections = ChatMessage(
        id=uuid4(),
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content="<active_selections>selected</active_selections>",
        metadata_json={"selections": [_valid_selection().to_metadata()]},
        is_generated_context=True,
        context_event="active_selections",
        context_human_message_id=human_id,
    )

    reading_position_record = GeneratedContextRecord.from_message(reading_position)
    active_selections_record = GeneratedContextRecord.from_message(active_selections)

    assert reading_position_record is not None
    assert active_selections_record is not None
    assert generated_context_record_order_key(
        reading_position_record,
        message_id=reading_position.id,
    ) < generated_context_record_order_key(
        active_selections_record,
        message_id=active_selections.id,
    )
