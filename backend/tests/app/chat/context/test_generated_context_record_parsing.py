from __future__ import annotations

from dataclasses import fields
import inspect
from uuid import uuid4

import pytest

import app.chat.context.events.active_selections as active_selections_module
import app.chat.context.events.mentioned_statements as mentioned_statements_module
import app.chat.context.events.project_documents as project_documents_module
import app.chat.context.events.reading_position as reading_position_module
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.mentioned_statements import mentioned_statements_draft
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_snapshots import (
    ActiveSelectionsContextSnapshot,
    GeneratedContextSnapshotDecodeError,
    MentionedStatementsContextSnapshot,
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
    hydrate_generated_context_snapshot,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)
from app.chat.schemas import ActiveSelectionRequest
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import MentionedStatementSnapshot


def _selection(document_id: str):
    return ActiveSelectionRequest.model_validate(
        {
            "document_id": document_id,
            "document_title": "Paper.pdf",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "text": "selected text",
        }
    ).to_chat_selection_snapshot()


def _project_event(document_id: str) -> ProjectDocumentContextEvent:
    return ProjectDocumentContextEvent(
        item={
            "id": document_id,
            "title": "Paper.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        },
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


def _mentioned_statement(document_id: str) -> MentionedStatementSnapshot:
    return MentionedStatementSnapshot(
        document_id=document_id,
        document_title="Paper.pdf",
        statement_index=1,
        name="Theorem 1",
        reference_names=("Lemma 1",),
        used_by_names=("Corollary 2",),
        markdown_start_line=10,
        markdown_end_line=12,
        proof_markdown_start_line=14,
        proof_markdown_end_line=18,
    )


def test_every_generated_context_variant_round_trips_canonical_metadata() -> None:
    document_id = str(uuid4())
    snapshots = (
        ActiveSelectionsContextSnapshot(selections=(_selection(document_id),)),
        ReadingPositionContextSnapshot(
            current_pdf=CurrentPdfContext(
                name="Paper.pdf",
                document_id=document_id,
                page={
                    "document_id": document_id,
                    "page_index": 1,
                    "page_number": 2,
                    "markdown_start_line": 8,
                },
            )
        ),
        ProjectDocumentsContextSnapshot(
            event="project_document_added",
            project_document_events=(_project_event(document_id),),
        ),
        ProjectDocumentsContextSnapshot(
            event="project_document_changed",
            project_document_events=(_project_event(document_id),),
        ),
        MentionedStatementsContextSnapshot(
            mentioned_statements=(_mentioned_statement(document_id),)
        ),
    )

    for snapshot in snapshots:
        metadata = snapshot.to_metadata()
        hydrated = hydrate_generated_context_snapshot(snapshot.event, metadata)

        assert hydrated == snapshot
        assert hydrated.to_metadata() == metadata


def test_active_selection_variant_reuses_canonical_selection_snapshot() -> None:
    selection = _selection(str(uuid4()))

    hydrated = hydrate_generated_context_snapshot(
        "active_selections",
        {"selections": [selection.to_metadata()]},
    )

    assert isinstance(hydrated, ActiveSelectionsContextSnapshot)
    assert hydrated.selections == (selection,)
    assert hydrated.selections[0] is not selection


def test_draft_and_record_have_only_one_event_snapshot_representation() -> None:
    assert [field.name for field in fields(GeneratedContextMessageDraft)] == [
        "snapshot",
        "content",
    ]
    assert [field.name for field in fields(GeneratedContextRecord)] == [
        "human_message_id",
        "snapshot",
    ]
    for snapshot_type in (
        ActiveSelectionsContextSnapshot,
        ReadingPositionContextSnapshot,
        MentionedStatementsContextSnapshot,
    ):
        assert "event" not in inspect.signature(snapshot_type).parameters


def test_record_owns_the_single_generated_context_hydration_call() -> None:
    source = inspect.getsource(GeneratedContextRecord.from_message)

    assert source.count("hydrate_generated_context_snapshot") == 1


def test_draft_event_and_metadata_are_derived_from_snapshot() -> None:
    snapshot = MentionedStatementsContextSnapshot(
        mentioned_statements=(_mentioned_statement(str(uuid4())),)
    )
    draft = GeneratedContextMessageDraft(snapshot=snapshot, content="frozen content")

    assert draft.event == snapshot.event
    assert draft.metadata_json == snapshot.to_metadata()
    assert draft.content == "frozen content"


def test_mentioned_statement_write_path_has_no_metadata_hydration() -> None:
    source = inspect.getsource(mentioned_statements_draft)

    assert "from_metadata" not in source
    assert "hydrate" not in source


def test_event_modules_no_longer_define_record_parsers_or_payload_accessors() -> None:
    for module in (
        active_selections_module,
        reading_position_module,
        project_documents_module,
        mentioned_statements_module,
    ):
        public_names = {name for name in vars(module) if not name.startswith("_")}
        assert not any(name.startswith("parse_") for name in public_names)
        assert not any(
            name.endswith("_from_generated_context_record") for name in public_names
        )


def test_present_undecodable_variant_fails_as_one_snapshot() -> None:
    with pytest.raises(
        GeneratedContextSnapshotDecodeError,
        match="active_selections",
    ):
        hydrate_generated_context_snapshot(
            "active_selections",
            {
                "selections": [
                    _selection(str(uuid4())).to_metadata(),
                    {"text": "missing canonical fields"},
                ]
            },
        )
