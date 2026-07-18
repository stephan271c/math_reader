from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
    ProjectDocumentContextItem,
)
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


def _item() -> ProjectDocumentContextItem:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "no_ocr_markdown",
        "is_current": False,
    }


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
    return {"item": _item(), "snapshot": _snapshot_metadata()}


def test_project_document_context_event_round_trips_fresh_metadata() -> None:
    event = ProjectDocumentContextEvent.from_context_item(
        item=_item(),
        snapshot=_snapshot(),
    )

    first = event.to_metadata()
    hydrated = ProjectDocumentContextEvent.from_metadata(first)
    second = hydrated.to_metadata()
    first["item"]["title"] = "mutated"
    first["snapshot"]["checksum_sha256"] = "mutated"

    assert hydrated == event
    assert second == _event_metadata()
    assert second["item"] is not first["item"]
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
    metadata["item"]["status"] = status
    metadata["snapshot"]["status"] = "indexed"

    event = ProjectDocumentContextEvent.from_metadata(metadata)

    assert event.item.status == status
    assert event.snapshot.status == "indexed"


def test_project_document_context_event_rejects_unknown_stored_status() -> None:
    metadata = _event_metadata()
    metadata["item"]["status"] = "uploaded"  # type: ignore[typeddict-item]

    with pytest.raises(TypeError, match="mechanically undecodable"):
        ProjectDocumentContextEvent.from_metadata(metadata)


def test_project_document_context_event_missing_canonical_field_fails() -> None:
    metadata = _event_metadata()
    del metadata["item"]["title"]

    with pytest.raises(KeyError, match="title"):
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


def test_project_document_context_event_owns_source_item_and_exposes_frozen_facts() -> (
    None
):
    item = _item()
    event = ProjectDocumentContextEvent.from_context_item(
        item=item,
        snapshot=_snapshot(),
    )

    item["title"] = "Mutated source.pdf"
    first = event.to_metadata()
    first["item"]["title"] = "Mutated materialization.pdf"

    assert event.item.title == "Paper.pdf"
    assert event.to_metadata() == _event_metadata()
    with pytest.raises(FrozenInstanceError):
        event.item.title = "Cannot mutate.pdf"  # type: ignore[misc]
