from __future__ import annotations

from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.project_documents import project_document_added_draft
from app.chat.context.events.reading_position import reading_position_draft
from app.chat.context.events.registry import (
    GeneratedContextBuildInputs,
    build_generated_context_drafts,
    context_event_order,
    generated_context_event_definitions,
)
from app.chat.context.generated_snapshots import (
    ActiveSelectionsContextSnapshot,
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
)
from app.chat.context.types import CurrentPdfPageContext
from app.chat.schemas import ActiveSelectionRequest
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot


def _selection(document_id: str):
    return ActiveSelectionRequest.model_validate(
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


def _document_event(document_id: str, title: str) -> ProjectDocumentContextEvent:
    return ProjectDocumentContextEvent.from_context_item(
        item={
            "id": document_id,
            "title": title,
            "status": "no_ocr_markdown",
            "is_current": False,
        },
        snapshot=ProjectDocumentSnapshot(
            id=document_id,
            title=title,
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
    )


def _mentioned_statement(document_id: str) -> MentionedStatementSnapshot:
    return MentionedStatementSnapshot(
        document_id=document_id,
        document_title="Paper.pdf",
        statement_index=1,
        name="Theorem 1",
        reference_names=(),
        used_by_names=(),
        markdown_start_line=1,
        markdown_end_line=2,
        proof_markdown_start_line=None,
        proof_markdown_end_line=None,
    )


def test_registry_declares_stable_generated_context_order() -> None:
    definitions = generated_context_event_definitions()

    assert [definition.event for definition in definitions] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selections",
    ]
    assert [context_event_order(definition.event) for definition in definitions] == [
        0,
        1,
        2,
        3,
        4,
    ]


def test_builders_construct_one_snapshot_and_derive_persistence_fields() -> None:
    document_id = str(uuid4())

    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=(_selection(document_id),),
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
            project_documents_added=(_document_event(document_id, "Added.pdf"),),
            project_documents_changed=(_document_event(document_id, "Changed.pdf"),),
            mentioned_statements=(_mentioned_statement(document_id),),
        )
    )

    assert [draft.event for draft in drafts] == [
        "project_document_added",
        "project_document_changed",
        "reading_position",
        "mentioned_statements",
        "active_selections",
    ]
    assert [type(draft.snapshot) for draft in drafts] == [
        ProjectDocumentsContextSnapshot,
        ProjectDocumentsContextSnapshot,
        ReadingPositionContextSnapshot,
        MentionedStatementsContextSnapshot,
        ActiveSelectionsContextSnapshot,
    ]
    assert all(draft.metadata_json == draft.snapshot.to_metadata() for draft in drafts)


def test_builders_skip_absent_optional_context() -> None:
    drafts = build_generated_context_drafts(
        GeneratedContextBuildInputs(
            selections=(),
            current_pdf=CurrentPdfContext(),
            include_reading_position=True,
            project_documents_added=(),
            project_documents_changed=(),
            mentioned_statements=(),
        )
    )

    assert drafts == ()


def test_reading_position_draft_owns_page_and_returns_fresh_metadata() -> None:
    document_id = str(uuid4())
    page: CurrentPdfPageContext = {
        "document_id": document_id,
        "page_index": 1,
        "page_number": 2,
        "markdown_start_line": 10,
        "markdown_end_line": 14,
        "mapping_method": "alignment",
        "confidence": "high",
    }
    draft = reading_position_draft(
        CurrentPdfContext(
            name="Paper.pdf",
            document_id=document_id,
            page=page,
        ),
        include=True,
    )
    assert draft is not None
    assert isinstance(draft.snapshot, ReadingPositionContextSnapshot)
    expected_content = draft.content
    expected_metadata = draft.metadata_json

    page["document_id"] = "mutated-document"
    page["page_number"] = 99
    page["markdown_start_line"] = 999

    assert draft.snapshot.render() == expected_content
    assert draft.metadata_json == expected_metadata
    returned_page = expected_metadata["current_pdf_page"]
    assert returned_page is not None
    returned_page["page_number"] = 88
    assert draft.metadata_json["current_pdf_page"] == {
        "document_id": document_id,
        "page_index": 1,
        "page_number": 2,
        "markdown_start_line": 10,
        "markdown_end_line": 14,
        "mapping_method": "alignment",
        "confidence": "high",
    }
    assert draft.snapshot.page is not None
    with pytest.raises(FrozenInstanceError):
        draft.snapshot.page.page_number = 3  # type: ignore[misc]


def test_project_document_draft_owns_item_and_returns_fresh_metadata() -> None:
    document_id = str(uuid4())
    item: ProjectDocumentContextItem = {
        "id": document_id,
        "title": "Paper.pdf",
        "status": "no_ocr_markdown",
        "is_current": False,
    }
    event = ProjectDocumentContextEvent.from_context_item(
        item=item,
        snapshot=ProjectDocumentSnapshot(
            id=document_id,
            title="Paper.pdf",
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
    )
    draft = project_document_added_draft((event,))
    assert draft is not None
    assert isinstance(draft.snapshot, ProjectDocumentsContextSnapshot)
    expected_content = draft.content
    expected_metadata = draft.metadata_json

    item["title"] = "Mutated source.pdf"
    item["status"] = "fully_indexed"

    assert draft.snapshot.render() == expected_content
    assert draft.metadata_json == expected_metadata
    expected_metadata["project_document_events"][0]["item"]["title"] = (
        "Mutated materialization.pdf"
    )
    assert draft.metadata_json["project_document_events"][0]["item"]["title"] == (
        "Paper.pdf"
    )
    with pytest.raises(FrozenInstanceError):
        event.item.title = "Cannot mutate.pdf"  # type: ignore[misc]
