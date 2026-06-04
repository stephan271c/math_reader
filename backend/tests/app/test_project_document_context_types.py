from __future__ import annotations

import pytest

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
    project_document_context_event_from_metadata,
    project_document_snapshot_context_from_metadata,
)


def _valid_item() -> ProjectDocumentContextItem:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "no_ocr_markdown",
        "is_current": False,
    }


def _valid_snapshot() -> ProjectDocumentSnapshotContext:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "uploaded",
        "checksum_sha256": None,
        "source_pdf_sha256": None,
        "ocr_markdown_sha256": None,
        "ocr_blocks_sha256": None,
    }


def _valid_event_metadata() -> ProjectDocumentContextEventMetadata:
    return {"item": _valid_item(), "snapshot": _valid_snapshot()}


def test_project_document_context_event_to_metadata_returns_fresh_leaf_dicts() -> None:
    event = ProjectDocumentContextEvent(item=_valid_item(), snapshot=_valid_snapshot())

    first = event.to_metadata()
    second = event.to_metadata()
    first["item"]["title"] = "mutated"
    first["snapshot"]["checksum_sha256"] = "mutated"

    assert first["item"] is not event.item
    assert first["snapshot"] is not event.snapshot
    assert second["item"] is not first["item"]
    assert second["snapshot"] is not first["snapshot"]
    assert event.item["title"] == "Paper.pdf"
    assert event.snapshot["checksum_sha256"] is None
    assert second == _valid_event_metadata()


@pytest.mark.parametrize(
    "missing_key",
    [
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    ],
)
def test_project_document_snapshot_context_from_metadata_rejects_missing_digest_keys(
    missing_key: str,
) -> None:
    snapshot = dict(_valid_snapshot())
    del snapshot[missing_key]

    assert project_document_snapshot_context_from_metadata(snapshot) is None


def test_project_document_snapshot_context_from_metadata_accepts_none_digests() -> None:
    assert (
        project_document_snapshot_context_from_metadata(_valid_snapshot())
        == _valid_snapshot()
    )


def test_project_document_context_event_from_metadata_accepts_full_canonical_event() -> (
    None
):
    assert project_document_context_event_from_metadata(
        _valid_event_metadata()
    ) == ProjectDocumentContextEvent(item=_valid_item(), snapshot=_valid_snapshot())


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"item": _valid_item()},
        {"snapshot": _valid_snapshot()},
        {"item": {**_valid_item(), "id": 7}, "snapshot": _valid_snapshot()},
        {"item": {**_valid_item(), "title": False}, "snapshot": _valid_snapshot()},
        {"item": {**_valid_item(), "status": None}, "snapshot": _valid_snapshot()},
        {
            "item": {**_valid_item(), "is_current": "yes"},
            "snapshot": _valid_snapshot(),
        },
        {"item": _valid_item(), "snapshot": {**_valid_snapshot(), "id": 7}},
        {"item": _valid_item(), "snapshot": {**_valid_snapshot(), "title": False}},
        {"item": _valid_item(), "snapshot": {**_valid_snapshot(), "status": None}},
        {
            "item": _valid_item(),
            "snapshot": {
                key: value
                for key, value in _valid_snapshot().items()
                if key != "checksum_sha256"
            },
        },
        {
            "item": _valid_item(),
            "snapshot": {**_valid_snapshot(), "ocr_blocks_sha256": 123},
        },
        {"item": _valid_item(), "snapshot": "bad"},
    ],
)
def test_project_document_context_event_from_metadata_rejects_malformed(
    metadata: object,
) -> None:
    assert project_document_context_event_from_metadata(metadata) is None
