from __future__ import annotations

from dataclasses import FrozenInstanceError
from uuid import uuid4

import pytest

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.chat.context.events.mentioned_statements import mentioned_statements_draft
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
)
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot
from tests.app.chat_selection_helpers import admitted_chat_selection


def _selection(document_id: str):
    return admitted_chat_selection(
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
    )


def _document_event(document_id: str, title: str) -> ProjectDocumentContextEvent:
    return ProjectDocumentContextEvent(
        snapshot=ProjectDocumentSnapshot(
            id=document_id,
            title=title,
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
        model_status="no_ocr_markdown",
    )


def _mentioned_statement() -> MentionedStatementSnapshot:
    return MentionedStatementSnapshot(
        statement_index=1,
        name="Theorem 1",
        reference_names=("Lemma 1",),
        used_by_names=(),
        markdown_start_line=1,
        markdown_end_line=2,
        proof_markdown_start_line=None,
        proof_markdown_end_line=None,
    )


def _mentioned_context(document_id: str) -> MentionedStatementsContextSnapshot:
    return MentionedStatementsContextSnapshot(
        document_id=document_id,
        document_title="Paper.pdf",
        mentioned_statements=(_mentioned_statement(),),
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
                page=CurrentPdfPage(page_index=0, markdown_window=None),
            ),
            include_reading_position=True,
            project_documents_added=(_document_event(document_id, "Added.pdf"),),
            project_documents_changed=(_document_event(document_id, "Changed.pdf"),),
            mentioned_statements=_mentioned_context(document_id),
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
            mentioned_statements=None,
        )
    )

    assert drafts == ()


def test_reading_position_draft_owns_page_and_returns_fresh_metadata() -> None:
    document_id = str(uuid4())
    page = CurrentPdfPage(
        page_index=1,
        markdown_window=CurrentPdfMarkdownLineWindow(
            start_line=10,
            end_line=14,
            confidence="high",
        ),
    )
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

    assert draft.snapshot.render() == expected_content
    assert draft.metadata_json == expected_metadata
    returned_page = expected_metadata["current_pdf"]["page"]
    assert returned_page is not None
    returned_page["page_index"] = 88
    assert draft.metadata_json["current_pdf"]["page"] == {
        "page_index": 1,
        "markdown_window": {
            "start_line": 10,
            "end_line": 14,
            "confidence": "high",
        },
    }
    assert draft.snapshot.current_pdf.page is not None
    with pytest.raises(FrozenInstanceError):
        draft.snapshot.current_pdf.page.page_index = 3  # type: ignore[misc]


def test_project_document_draft_owns_snapshot_and_returns_fresh_metadata() -> None:
    document_id = str(uuid4())
    event = ProjectDocumentContextEvent(
        snapshot=ProjectDocumentSnapshot(
            id=document_id,
            title="Paper.pdf",
            status="uploaded",
            checksum_sha256=None,
            source_pdf_sha256=None,
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
        ),
        model_status="no_ocr_markdown",
    )
    draft = project_document_added_draft((event,))
    assert draft is not None
    assert isinstance(draft.snapshot, ProjectDocumentsContextSnapshot)
    expected_content = draft.content
    expected_metadata = draft.metadata_json

    assert draft.snapshot.render() == expected_content
    assert draft.metadata_json == expected_metadata
    expected_metadata["project_document_events"][0]["snapshot"]["title"] = (
        "Mutated materialization.pdf"
    )
    assert (
        draft.metadata_json["project_document_events"][0]["snapshot"]["title"]
        == "Paper.pdf"
    )
    assert "is_current" not in draft.metadata_json["project_document_events"][0]
    with pytest.raises(FrozenInstanceError):
        event.model_status = "fully_indexed"  # type: ignore[misc]


def test_mentioned_statement_draft_owns_one_document_and_fresh_metadata() -> None:
    document_id = str(uuid4())
    snapshot = _mentioned_context(document_id)
    draft = mentioned_statements_draft(snapshot)

    assert draft is not None
    expected_content = draft.content
    metadata = draft.metadata_json
    child_metadata = metadata["mentioned_statements"][0]

    assert metadata["document_id"] == document_id
    assert metadata["document_title"] == "Paper.pdf"
    assert "document_id" not in child_metadata
    assert "document_title" not in child_metadata
    metadata["document_title"] = "Mutated materialization.pdf"
    child_metadata["reference_names"].append("Mutated Lemma")
    assert draft.content == expected_content
    assert draft.metadata_json == {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "mentioned_statements": [_mentioned_statement().to_metadata()],
    }
    with pytest.raises(FrozenInstanceError):
        snapshot.document_title = "Mutated.pdf"  # type: ignore[misc]
