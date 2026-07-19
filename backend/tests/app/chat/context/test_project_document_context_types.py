from __future__ import annotations

from dataclasses import FrozenInstanceError, fields

import pytest

from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
)
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


def _snapshot_metadata() -> ProjectDocumentSnapshotMetadata:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "uploaded",
        "checksum_sha256": None,
        "source_pdf_sha256": None,
        "ocr_markdown_sha256": None,
        "ocr_blocks_sha256": None,
    }


def _snapshot() -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id="doc-1",
        title="Paper.pdf",
        status="uploaded",
        checksum_sha256=None,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )


def _event_metadata() -> ProjectDocumentContextEventMetadata:
    return {
        "snapshot": _snapshot_metadata(),
        "model_status": "no_ocr_markdown",
    }


def test_project_document_context_event_round_trips_fresh_metadata() -> None:
    event = ProjectDocumentContextEvent(
        snapshot=_snapshot(),
        model_status="no_ocr_markdown",
    )

    first = event.to_metadata()
    hydrated = ProjectDocumentContextEvent.from_metadata(first)
    second = hydrated.to_metadata()
    first["model_status"] = "fully_indexed"
    first["snapshot"]["title"] = "mutated"
    first["snapshot"]["checksum_sha256"] = "mutated"

    assert hydrated == event
    assert second == _event_metadata()
    assert second["snapshot"] is not first["snapshot"]


@pytest.mark.parametrize(
    "status",
    [
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    ],
)
def test_project_document_context_event_hydration_preserves_stored_status(
    status: ModelDocumentStatus,
) -> None:
    metadata = _event_metadata()
    metadata["model_status"] = status
    metadata["snapshot"]["status"] = "indexed"

    event = ProjectDocumentContextEvent.from_metadata(metadata)

    assert event.model_status == status
    assert event.snapshot.status == "indexed"


def test_project_document_context_event_rejects_unknown_stored_status() -> None:
    metadata = _event_metadata()
    metadata["model_status"] = "uploaded"  # type: ignore[typeddict-item]

    with pytest.raises(TypeError, match="model status is undecodable"):
        ProjectDocumentContextEvent.from_metadata(metadata)


def test_project_document_context_event_missing_canonical_field_fails() -> None:
    metadata = _event_metadata()
    del metadata["model_status"]

    with pytest.raises(TypeError, match="exact canonical keys"):
        ProjectDocumentContextEvent.from_metadata(metadata)


def test_project_document_context_event_rejects_old_item_snapshot_pair() -> None:
    metadata: dict[str, object] = {
        "item": {
            "id": "other-doc",
            "title": "Other.pdf",
            "status": "no_ocr_markdown",
            "is_current": False,
        },
        "snapshot": _snapshot_metadata(),
    }

    with pytest.raises(TypeError, match="exact canonical keys"):
        ProjectDocumentContextEvent.from_metadata(metadata)


def test_project_document_snapshot_serializes_without_derived_has_ocr() -> None:
    snapshot = ProjectDocumentSnapshot(
        id="doc-1",
        title="Ready.pdf",
        status="ocr_ready",
        checksum_sha256=None,
        source_pdf_sha256=None,
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
    )

    assert snapshot.has_ocr is True
    assert "has_ocr" not in snapshot.to_metadata()


def test_project_document_context_event_has_one_identity_and_title_authority() -> None:
    event = ProjectDocumentContextEvent(
        snapshot=_snapshot(),
        model_status="fully_indexed",
    )

    first = event.to_metadata()
    first["snapshot"]["title"] = "Mutated materialization.pdf"

    assert [field.name for field in fields(ProjectDocumentContextEvent)] == [
        "snapshot",
        "model_status",
    ]
    assert event.snapshot.id == "doc-1"
    assert event.snapshot.title == "Paper.pdf"
    assert event.model_status == "fully_indexed"
    assert event.to_metadata()["snapshot"] == _snapshot_metadata()
    assert "is_current" not in event.to_metadata()
    with pytest.raises(FrozenInstanceError):
        event.model_status = "no_ocr_markdown"  # type: ignore[misc]
