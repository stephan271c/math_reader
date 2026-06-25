from __future__ import annotations

from collections.abc import Mapping

import pytest

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
    ProjectDocumentContextItem,
    project_document_context_event_from_metadata,
    project_documents_context_from_metadata,
)
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


_ITEM_REQUIRED_KEYS = ("id", "title", "status", "is_current")
_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)
_SNAPSHOT_REQUIRED_KEYS = (
    "id",
    "title",
    "status",
    *_SNAPSHOT_DIGEST_KEYS,
)


def _valid_item() -> ProjectDocumentContextItem:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "no_ocr_markdown",
        "is_current": False,
    }


def _valid_snapshot() -> ProjectDocumentSnapshotMetadata:
    return {
        "id": "doc-1",
        "title": "Paper.pdf",
        "status": "uploaded",
        "checksum_sha256": None,
        "source_pdf_sha256": None,
        "ocr_markdown_sha256": None,
        "ocr_blocks_sha256": None,
    }


def _valid_snapshot_object() -> ProjectDocumentSnapshot:
    snapshot = ProjectDocumentSnapshot.from_metadata(_valid_snapshot())
    assert snapshot is not None
    return snapshot


def _without_key(value: Mapping[str, object], key: str) -> dict[str, object]:
    return {
        item_key: item_value
        for item_key, item_value in value.items()
        if item_key != key
    }


def _valid_event_metadata() -> ProjectDocumentContextEventMetadata:
    return {"item": _valid_item(), "snapshot": _valid_snapshot()}


def test_project_documents_context_from_metadata_accepts_valid_context() -> None:
    assert project_documents_context_from_metadata(
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [_valid_item()],
        }
    ) == {
        "total_count": 1,
        "rendered_count": 1,
        "truncated": False,
        "items": [_valid_item()],
    }


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [_valid_item()],
            "extra": "legacy",
        },
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [{**_valid_item(), "extra": "legacy"}],
        },
    ],
)
def test_project_documents_context_from_metadata_ignores_extra_keys(
    metadata: object,
) -> None:
    assert project_documents_context_from_metadata(metadata) == {
        "total_count": 1,
        "rendered_count": 1,
        "truncated": False,
        "items": [_valid_item()],
    }


@pytest.mark.parametrize(
    "metadata",
    [
        "bad",
        {},
        {
            "total_count": True,
            "rendered_count": 1,
            "truncated": False,
            "items": [_valid_item()],
        },
        {
            "total_count": 1,
            "rendered_count": False,
            "truncated": False,
            "items": [_valid_item()],
        },
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": "no",
            "items": [_valid_item()],
        },
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": "bad",
        },
        {
            "total_count": 1,
            "rendered_count": 1,
            "truncated": False,
            "items": [{**_valid_item(), "is_current": "yes"}],
        },
    ],
)
def test_project_documents_context_from_metadata_rejects_malformed(
    metadata: object,
) -> None:
    assert project_documents_context_from_metadata(metadata) is None


def test_project_document_context_event_to_metadata_returns_fresh_leaf_dicts() -> None:
    event = ProjectDocumentContextEvent(
        item=_valid_item(),
        snapshot=_valid_snapshot_object(),
    )

    first = event.to_metadata()
    second = event.to_metadata()
    first["item"]["title"] = "mutated"
    first["snapshot"]["checksum_sha256"] = "mutated"

    assert first["item"] is not event.item
    assert first["snapshot"] is not event.snapshot
    assert second["item"] is not first["item"]
    assert second["snapshot"] is not first["snapshot"]
    assert event.item["title"] == "Paper.pdf"
    assert event.snapshot.checksum_sha256 is None
    assert second == _valid_event_metadata()


@pytest.mark.parametrize(
    "missing_key",
    _SNAPSHOT_DIGEST_KEYS,
)
def test_project_document_snapshot_domain_parser_rejects_missing_digest_keys(
    missing_key: str,
) -> None:
    assert (
        ProjectDocumentSnapshot.from_metadata(
            _without_key(_valid_snapshot(), missing_key)
        )
        is None
    )


def test_project_document_snapshot_domain_parser_accepts_none_digests() -> None:
    assert (
        ProjectDocumentSnapshot.from_metadata(_valid_snapshot())
        == _valid_snapshot_object()
    )


def test_project_document_snapshot_domain_parser_ignores_extra_keys() -> None:
    assert (
        ProjectDocumentSnapshot.from_metadata(
            {**_valid_snapshot(), "legacy_snapshot_key": "ignored"}
        )
        == _valid_snapshot_object()
    )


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


def test_project_document_context_event_from_metadata_accepts_full_canonical_event() -> (
    None
):
    assert project_document_context_event_from_metadata(
        _valid_event_metadata()
    ) == ProjectDocumentContextEvent(
        item=_valid_item(),
        snapshot=_valid_snapshot_object(),
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {**_valid_event_metadata(), "extra": "legacy"},
        {
            "item": {**_valid_item(), "extra": "legacy"},
            "snapshot": _valid_snapshot(),
        },
        {
            "item": _valid_item(),
            "snapshot": {**_valid_snapshot(), "extra": "legacy"},
        },
    ],
)
def test_project_document_context_event_from_metadata_ignores_extra_keys(
    metadata: object,
) -> None:
    assert project_document_context_event_from_metadata(
        metadata
    ) == ProjectDocumentContextEvent(
        item=_valid_item(),
        snapshot=_valid_snapshot_object(),
    )


@pytest.mark.parametrize("missing_key", _ITEM_REQUIRED_KEYS)
def test_project_document_context_event_from_metadata_rejects_missing_item_keys(
    missing_key: str,
) -> None:
    assert (
        project_document_context_event_from_metadata(
            {
                "item": _without_key(_valid_item(), missing_key),
                "snapshot": _valid_snapshot(),
            }
        )
        is None
    )


@pytest.mark.parametrize("missing_key", _SNAPSHOT_REQUIRED_KEYS)
def test_project_document_context_event_from_metadata_rejects_missing_snapshot_keys(
    missing_key: str,
) -> None:
    assert (
        project_document_context_event_from_metadata(
            {
                "item": _valid_item(),
                "snapshot": _without_key(_valid_snapshot(), missing_key),
            }
        )
        is None
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"item": _valid_item()},
        {"snapshot": _valid_snapshot()},
        {"item": "bad", "snapshot": _valid_snapshot()},
        {"item": _valid_item(), "snapshot": "bad"},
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
            "snapshot": {**_valid_snapshot(), "ocr_blocks_sha256": 123},
        },
    ],
)
def test_project_document_context_event_from_metadata_rejects_malformed(
    metadata: object,
) -> None:
    assert project_document_context_event_from_metadata(metadata) is None
