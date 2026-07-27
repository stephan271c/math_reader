from __future__ import annotations

from uuid import uuid4

import pytest

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.turn_context_snapshot import (
    TurnContextBuildInputs,
    TurnContextMessage,
    TurnContextSnapshotDecodeError,
    TurnContextSnapshotV1,
    frozen_model_context_from_metadata,
    project_documents_from_turn_context_metadata,
    reading_position_from_metadata,
    selections_from_turn_context_metadata,
    snapshot_from_turn_context,
)
from app.chat.schemas import ChatMessageRead


def _reading_inputs() -> TurnContextBuildInputs:
    return TurnContextBuildInputs(
        selections=(),
        current_pdf=CurrentPdfContext.from_metadata(
            {
                "name": "Paper.pdf",
                "document_id": str(uuid4()),
                "page": {"page_index": 3, "markdown_window": None},
            },
            context="test reading position",
        ),
        include_reading_position=True,
    )


def test_turn_context_full_and_empty_round_trip_with_field_specific_tolerance() -> None:
    inputs = _reading_inputs()
    full = snapshot_from_turn_context(
        inputs=inputs,
        messages=(TurnContextMessage(content="historical bytes"),),
        prior_last_announced_reading_position=None,
    )
    empty = snapshot_from_turn_context(
        inputs=TurnContextBuildInputs(
            selections=(),
            current_pdf=inputs.current_pdf,
        ),
        messages=(),
        prior_last_announced_reading_position=full.last_announced_reading_position,
    )

    assert TurnContextSnapshotV1.from_metadata(full.to_metadata()) == full
    assert TurnContextSnapshotV1.from_metadata(empty.to_metadata()) == empty
    assert empty.frozen_model_context == ""
    assert empty.emitted_reading_position is None
    assert empty.last_announced_reading_position == full.emitted_reading_position

    malformed_unrelated = {
        "version": 1,
        "frozen_model_context": "frozen",
        "selections": "malformed but unrelated",
    }
    assert frozen_model_context_from_metadata(malformed_unrelated) == "frozen"
    with pytest.raises(TurnContextSnapshotDecodeError, match="exact V1 fields"):
        TurnContextSnapshotV1.from_metadata(malformed_unrelated)
    assert "turn_context_json" not in ChatMessageRead.model_json_schema()["properties"]


def test_field_projectors_ignore_malformed_unconsumed_snapshot_fields() -> None:
    reading_position = {
        "name": "Paper.pdf",
        "document_id": str(uuid4()),
        "page": {"page_index": 2, "markdown_window": None},
    }
    malformed_unconsumed = {
        "version": 1,
        "frozen_model_context": 123,
        "selections": "malformed",
        "project_documents_added": "malformed",
        "project_documents_changed": "malformed",
        "mentioned_statements": "malformed",
        "emitted_reading_position": "malformed",
        "last_announced_reading_position": reading_position,
    }

    assert (
        selections_from_turn_context_metadata(
            {**malformed_unconsumed, "selections": []}
        )
        == ()
    )
    assert (
        project_documents_from_turn_context_metadata(
            {**malformed_unconsumed, "project_documents_added": []},
            changed=False,
        )
        == ()
    )
    assert (
        reading_position_from_metadata(
            malformed_unconsumed,
            "last_announced_reading_position",
        ).to_metadata()
        == reading_position
    )
