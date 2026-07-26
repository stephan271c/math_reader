from __future__ import annotations

from dataclasses import fields
import inspect
from typing import get_type_hints
from uuid import uuid4

import pytest

import app.chat.context.events.active_selections as active_selections_module
import app.chat.context.events.mentioned_statements as mentioned_statements_module
import app.chat.context.events.project_documents as project_documents_module
import app.chat.context.events.reading_position as reading_position_module
from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.chat.context.events.mentioned_statements import mentioned_statements_draft
from app.chat.context.generated_metadata import (
    ActiveSelectionsContextMetadata,
    MentionedStatementsContextMetadata,
)
from app.chat.context.message_metadata_types import ChatMessageMetadata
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
from app.chat.context.selection_types import (
    ChatSelectionExpansionSnapshot,
    ChatSelectionExpansionSnapshotMetadata,
    ChatSelectionMarkdownLocationSnapshot,
    ChatSelectionMarkdownLocationSnapshotMetadata,
    ChatSelectionOffsetSnapshot,
    ChatSelectionOffsetSnapshotMetadata,
    ChatSelectionPageSnapshot,
    ChatSelectionPageSnapshotMetadata,
    ChatSelectionRectSnapshot,
    ChatSelectionRectSnapshotMetadata,
    ChatSelectionSnapshot,
    ChatSelectionSnapshotMetadata,
    ChatSelectionStatementLabelSnapshot,
    ChatSelectionStatementLabelSnapshotMetadata,
    ChatSelectionStatementSnapshot,
    ChatSelectionStatementSnapshotMetadata,
    chat_selection_snapshots_to_metadata,
    hydrate_chat_selection_snapshots,
)
from app.chat.runs.message_metadata import message_metadata_from_selections
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.types import (
    MentionedStatementSnapshot,
    MentionedStatementSnapshotMetadata,
)
from tests.app.chat_selection_helpers import admitted_chat_selection


def _selection(document_id: str):
    return admitted_chat_selection(
        {
            "document_id": document_id,
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "text": "selected text",
        },
        document_title="Paper.pdf",
    )


def _project_event(document_id: str) -> ProjectDocumentContextEvent:
    return ProjectDocumentContextEvent(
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


def _mentioned_statement() -> MentionedStatementSnapshot:
    return MentionedStatementSnapshot(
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
                page=CurrentPdfPage(
                    page_index=1,
                    markdown_window=CurrentPdfMarkdownLineWindow(
                        start_line=8,
                        end_line=9,
                        confidence="medium",
                    ),
                ),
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
            document_id=document_id,
            document_title="Paper.pdf",
            mentioned_statements=(_mentioned_statement(),),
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
    document_id = str(uuid4())
    snapshot = MentionedStatementsContextSnapshot(
        document_id=document_id,
        document_title="Paper.pdf",
        mentioned_statements=(_mentioned_statement(),),
    )
    draft = GeneratedContextMessageDraft(snapshot=snapshot, content="frozen content")

    assert draft.event == snapshot.event
    assert draft.metadata_json == snapshot.to_metadata()
    assert draft.content == "frozen content"


def test_mentioned_statement_context_has_one_document_identity_owner() -> None:
    assert [field.name for field in fields(MentionedStatementSnapshot)] == [
        "statement_index",
        "name",
        "reference_names",
        "used_by_names",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    ]
    assert [field.name for field in fields(MentionedStatementsContextSnapshot)] == [
        "document_id",
        "document_title",
        "mentioned_statements",
    ]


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


def test_unknown_project_document_status_fails_as_one_generated_snapshot() -> None:
    event = _project_event(str(uuid4()))
    metadata = event.to_metadata()
    metadata["model_status"] = "uploaded"  # type: ignore[typeddict-item]

    with pytest.raises(
        GeneratedContextSnapshotDecodeError,
        match="project_document_added",
    ):
        hydrate_generated_context_snapshot(
            "project_document_added",
            {"project_document_events": [metadata]},
        )


def test_old_child_owned_mentioned_statement_shape_is_not_runtime_supported() -> None:
    document_id = str(uuid4())
    with pytest.raises(
        GeneratedContextSnapshotDecodeError,
        match="mentioned_statements",
    ):
        hydrate_generated_context_snapshot(
            "mentioned_statements",
            {
                "document_id": document_id,
                "document_title": "Paper.pdf",
                "mentioned_statements": [
                    {
                        "document_id": document_id,
                        "document_title": "Paper.pdf",
                        **_mentioned_statement().to_metadata(),
                    }
                ],
            },
        )


def test_exact_legacy_mentioned_statement_shape_is_not_runtime_supported() -> None:
    document_id = str(uuid4())

    with pytest.raises(
        GeneratedContextSnapshotDecodeError,
        match="mentioned_statements",
    ):
        hydrate_generated_context_snapshot(
            "mentioned_statements",
            {
                "mentioned_statements": [
                    {
                        "document_id": document_id,
                        "document_title": "Paper.pdf",
                        **_mentioned_statement().to_metadata(),
                    }
                ]
            },
        )


def test_mentioned_statement_context_snapshot_requires_a_statement() -> None:
    with pytest.raises(
        ValueError,
        match="mentioned statement context must be non-empty",
    ):
        MentionedStatementsContextSnapshot(
            document_id=str(uuid4()),
            document_title="Paper.pdf",
            mentioned_statements=(),
        )


def test_empty_canonical_mentioned_statement_metadata_is_undecodable() -> None:
    with pytest.raises(
        GeneratedContextSnapshotDecodeError,
        match="mentioned_statements",
    ):
        hydrate_generated_context_snapshot(
            "mentioned_statements",
            {
                "document_id": str(uuid4()),
                "document_title": "Paper.pdf",
                "mentioned_statements": [],
            },
        )


def test_selection_serializers_expose_precise_shared_metadata_types() -> None:
    expected_return_types = (
        (ChatSelectionRectSnapshot, ChatSelectionRectSnapshotMetadata),
        (ChatSelectionPageSnapshot, ChatSelectionPageSnapshotMetadata),
        (ChatSelectionOffsetSnapshot, ChatSelectionOffsetSnapshotMetadata),
        (
            ChatSelectionMarkdownLocationSnapshot,
            ChatSelectionMarkdownLocationSnapshotMetadata,
        ),
        (
            ChatSelectionStatementLabelSnapshot,
            ChatSelectionStatementLabelSnapshotMetadata,
        ),
        (ChatSelectionStatementSnapshot, ChatSelectionStatementSnapshotMetadata),
        (ChatSelectionExpansionSnapshot, ChatSelectionExpansionSnapshotMetadata),
        (ChatSelectionSnapshot, ChatSelectionSnapshotMetadata),
    )

    for snapshot_type, metadata_type in expected_return_types:
        assert get_type_hints(snapshot_type.to_metadata)["return"] is metadata_type
    assert (
        get_type_hints(chat_selection_snapshots_to_metadata)["return"]
        == list[ChatSelectionSnapshotMetadata]
    )
    assert (
        get_type_hints(ActiveSelectionsContextMetadata)["selections"]
        == list[ChatSelectionSnapshotMetadata]
    )
    assert (
        get_type_hints(ChatMessageMetadata)["selections"]
        == list[ChatSelectionSnapshotMetadata]
    )
    assert (
        get_type_hints(MentionedStatementsContextMetadata)["mentioned_statements"]
        == list[MentionedStatementSnapshotMetadata]
    )


def test_selection_metadata_round_trips_complete_current_writer_shape() -> None:
    document_id = str(uuid4())
    selection = admitted_chat_selection(
        {
            "document_id": document_id,
            "document_title": "Paper.pdf",
            "pages": [
                {
                    "page_index": 2,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "text": "selected text",
            "raw_pdf_text": "raw selected text",
            "source_offsets": {"start": None, "end": None},
            "sentence_indices": [2, 4],
            "statements": [
                {
                    "statement_index": 7,
                    "name": "Theorem 7",
                    "statement_type": "theorem",
                    "author_label": "Main result",
                    "system_number": "7",
                    "labels": [{"kind": "latex", "type": "theorem", "label": "thm:7"}],
                    "references": [3],
                    "used_by": [9],
                    "reference_names": ["Lemma 3"],
                    "used_by_names": ["Corollary 9"],
                    "matched_parts": ["statement", "proof"],
                    "coverage": 0.75,
                    "markdown_location": {
                        "start_line": 10,
                        "end_line": 12,
                        "start_offset": None,
                        "end_offset": None,
                    },
                    "proof_markdown_location": {
                        "start_line": None,
                        "end_line": None,
                        "start_offset": 120,
                        "end_offset": 180,
                    },
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 5, "end": 20},
                "expanded_offsets": {"start": 1, "end": 30},
                "threshold": 0.5,
                "expanded_statement_indices": [7],
                "expanded_statement_names": ["Theorem 7"],
            },
        }
    )

    metadata = selection.to_metadata()
    generated_metadata = ActiveSelectionsContextSnapshot(
        selections=(selection,)
    ).to_metadata()
    human_metadata = message_metadata_from_selections((selection,))

    assert generated_metadata == {"selections": [metadata]}
    assert human_metadata == {
        "message_schema_version": 1,
        "selections": [metadata],
    }
    assert hydrate_chat_selection_snapshots([metadata])[0].to_metadata() == metadata
    assert metadata["source_offsets"] == {"start": None, "end": None}
    assert metadata["statements"][0]["markdown_location"] == {
        "start_line": 10,
        "end_line": 12,
        "start_offset": None,
        "end_offset": None,
    }
    assert metadata["statements"][0]["proof_markdown_location"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": 120,
        "end_offset": 180,
    }


def test_selection_current_writer_omits_absent_optional_fields() -> None:
    metadata = _selection(str(uuid4())).to_metadata()

    assert set(metadata) == {"document_id", "pages", "text", "document_title"}
