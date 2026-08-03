from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.documents.schemas import (
    DOCUMENT_ANNOTATION_MAX_COUNT,
    DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION,
    DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES,
    DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    DocumentAnnotationSnapshot,
    SaveDocumentAnnotationsRequest,
    DocumentChatAnchorCreate,
    DocumentChatAnchorPageCreate,
    DocumentStatementLinesCitationTarget,
    DocumentStatementPdfCitationTarget,
)
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex


SENTENCE_INDEX_ADAPTER = TypeAdapter(SentenceIndex)


def _annotation(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "id": "annotation-1",
        "page_index": 0,
        "type": 9,
        "rect": {
            "origin": {"x": 1.0, "y": 2.0},
            "size": {"width": 3.0, "height": 4.0},
        },
    }
    value.update(overrides)
    return value


def _snapshot(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "version": 1,
        "annotations": [_annotation()],
        "deleted_annotation_ids": [],
    }
    value.update(overrides)
    return value


@pytest.mark.parametrize(
    "annotation",
    [
        _annotation(custom={"transient": True}),
        _annotation(runtime_handle="viewer-owned"),
        _annotation(contents="x" * (DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH + 1)),
        _annotation(
            vertices=[
                {"x": float(index), "y": 0.0}
                for index in range(DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS + 1)
            ]
        ),
        _annotation(
            rect={
                "origin": {"x": float("nan"), "y": 0.0},
                "size": {"width": 1.0, "height": 1.0},
            }
        ),
        _annotation(
            rect={
                "origin": {"x": 0.0, "y": 0.0},
                "size": {"width": -1.0, "height": 1.0},
            }
        ),
    ],
)
def test_annotation_snapshot_rejects_unbounded_or_unknown_annotation_fields(
    annotation: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        DocumentAnnotationSnapshot.model_validate(_snapshot(annotations=[annotation]))


def test_annotation_snapshot_rejects_duplicate_or_overlapping_ids() -> None:
    annotation = _annotation()
    with pytest.raises(ValidationError, match="unique"):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(annotations=[annotation, annotation])
        )
    with pytest.raises(ValidationError, match="disjoint"):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(deleted_annotation_ids=[annotation["id"]])
        )


@pytest.mark.parametrize("invalid_type", [True, 1.0])
def test_annotation_object_rejects_non_integer_literal_types(
    invalid_type: object,
) -> None:
    with pytest.raises(ValidationError, match="type must be an integer"):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(annotations=[_annotation(type=invalid_type)])
        )


@pytest.mark.parametrize("invalid_version", [True, 1.0])
def test_annotation_snapshot_rejects_non_integer_literal_versions(
    invalid_version: object,
) -> None:
    with pytest.raises(ValidationError, match="version must be an integer"):
        DocumentAnnotationSnapshot.model_validate(_snapshot(version=invalid_version))


def test_annotation_object_accepts_stable_base_and_text_annotation_fields() -> None:
    annotation = _annotation(
        type=1,
        unrotated_rect={
            "origin": {"x": 1.0, "y": 2.0},
            "size": {"width": 3.0, "height": 4.0},
        },
        state="Accepted",
        state_model="Review",
        name=2,
        icon=-1,
        created="2026-08-03T12:34:56.789Z",
        modified="2026-08-03T08:35:00-04:00",
    )

    snapshot = DocumentAnnotationSnapshot.model_validate(
        _snapshot(annotations=[annotation])
    )
    saved = snapshot.model_dump(mode="json", exclude_none=True)

    assert saved["annotations"][0]["unrotated_rect"] == annotation["unrotated_rect"]
    assert saved["annotations"][0]["state"] == "Accepted"
    assert saved["annotations"][0]["state_model"] == "Review"
    assert saved["annotations"][0]["name"] == 2
    assert saved["annotations"][0]["icon"] == -1
    assert saved["annotations"][0]["created"] == "2026-08-03T12:34:56.789Z"
    assert saved["annotations"][0]["modified"] == "2026-08-03T12:35:00.000Z"


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2026-08-03T15:04:05.123456Z", "2026-08-03T15:04:05.123Z"),
        ("2026-08-03T17:34:05.001+02:30", "2026-08-03T15:04:05.001Z"),
        ("2026-08-03T11:04:05-04:00", "2026-08-03T15:04:05.000Z"),
    ],
)
def test_annotation_object_normalizes_timestamps_to_javascript_iso_format(
    timestamp: str,
    expected: str,
) -> None:
    snapshot = DocumentAnnotationSnapshot.model_validate(
        _snapshot(annotations=[_annotation(created=timestamp)])
    )

    assert snapshot.annotations[0].created == expected


@pytest.mark.parametrize(
    "timestamp",
    [
        "2026-08-03T12:34:56",
        "not-a-timestamp",
        1_786_000_000,
        True,
        "9999-12-31T23:59:59-23:59",
        "0001-01-01T00:00:00+23:59",
        "2026-08-03T12:34:56.12345678901234567890123456789012345678901234567890Z",
    ],
)
def test_annotation_object_rejects_invalid_timestamps(timestamp: object) -> None:
    with pytest.raises(ValidationError):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(annotations=[_annotation(created=timestamp)])
        )


def test_annotation_snapshot_caps_combined_items() -> None:
    with pytest.raises(ValidationError, match="item count"):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(
                deleted_annotation_ids=[
                    f"source-{index}" for index in range(DOCUMENT_ANNOTATION_MAX_COUNT)
                ],
            )
        )


def test_annotation_snapshot_caps_aggregate_serialized_bytes() -> None:
    oversized_text = "x" * DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH
    annotations = [
        _annotation(id=f"annotation-{index}", contents=oversized_text)
        for index in range(
            DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES
            // DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH
            + 1
        )
    ]
    with pytest.raises(ValidationError, match="maximum size"):
        DocumentAnnotationSnapshot.model_validate(_snapshot(annotations=annotations))


def test_annotation_snapshot_counts_unicode_as_utf8_request_bytes() -> None:
    annotations = [
        _annotation(
            id=f"annotation-{index}",
            contents="é" * DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
        )
        for index in range(60)
    ]

    snapshot = DocumentAnnotationSnapshot.model_validate(
        _snapshot(annotations=annotations)
    )

    assert len(snapshot.annotations) == 60


@pytest.mark.parametrize(
    "revision",
    [True, 1.0, DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION + 1],
)
def test_annotation_save_request_rejects_non_db_safe_revisions(
    revision: object,
) -> None:
    with pytest.raises(ValidationError):
        SaveDocumentAnnotationsRequest.model_validate(
            {"expected_revision": revision, "snapshot": _snapshot()}
        )


def _region(index: int) -> dict[str, object]:
    return {"page_index": index, "bbox_2d": [0, 0, 1, 1]}


def _valid_anchor_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "thread_id": str(uuid4()),
        "selected_text": "selected integral",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
            }
        ],
    }
    body.update(overrides)
    return body


def test_document_chat_anchor_create_schema_accepts_composed_payload() -> None:
    anchor = DocumentChatAnchorCreate.model_validate(
        _valid_anchor_body(
            source_offsets={"start": 10, "end": 20},
            sentence_indices=[0, 2],
        )
    )

    assert anchor.thread_id is not None
    assert anchor.pages[0].page_index == 0
    assert anchor.pages[0].rects[0].x1 == 10
    assert anchor.source_offsets == SelectionOffsetRange(start=10, end=20)
    assert type(anchor.source_offsets) is SelectionOffsetRange
    assert anchor.sentence_indices == [0, 2]


def test_statement_lines_citation_target_rejects_more_than_64_regions() -> None:
    with pytest.raises(ValidationError):
        DocumentStatementLinesCitationTarget.model_validate(
            {"kind": "lines", "regions": [_region(index) for index in range(65)]}
        )


@pytest.mark.parametrize("oversized_field", ["pageIndices", "regions"])
def test_statement_pdf_citation_target_rejects_more_than_64_geometry_entries(
    oversized_field: str,
) -> None:
    payload: dict[str, object] = {
        "kind": "pdf",
        "pageIndices": [],
        "regions": [],
    }
    payload[oversized_field] = (
        list(range(65))
        if oversized_field == "pageIndices"
        else [_region(index) for index in range(65)]
    )

    with pytest.raises(ValidationError):
        DocumentStatementPdfCitationTarget.model_validate(payload)


def test_document_chat_anchor_create_rejects_empty_pages_wrapper_invariant() -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorCreate.model_validate(_valid_anchor_body(pages=[]))


def test_document_chat_anchor_page_create_accepts_valid_page_payload() -> None:
    page = DocumentChatAnchorPageCreate.model_validate(
        {"page_index": 0, "rects": [{"x0": 0, "y0": 0.5, "x1": 10, "y1": 5.5}]}
    )

    assert page.page_index == 0
    assert page.rects == [StrictSelectionRect(x0=0, y0=0.5, x1=10, y1=5.5)]


@pytest.mark.parametrize("page_index", [-1, "0", 0.0, True])
def test_document_chat_anchor_page_create_rejects_invalid_page_indexes(
    page_index: object,
) -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorPageCreate.model_validate(
            {
                "page_index": page_index,
                "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
            }
        )


def test_document_chat_anchor_page_create_rejects_empty_rects() -> None:
    with pytest.raises(ValidationError):
        DocumentChatAnchorPageCreate.model_validate({"page_index": 0, "rects": []})


def test_strict_selection_rect_accepts_valid_int_and_float_geometry() -> None:
    rect = StrictSelectionRect.model_validate({"x0": 0, "y0": 0.5, "x1": 10, "y1": 5.5})

    assert rect == StrictSelectionRect(x0=0, y0=0.5, x1=10, y1=5.5)


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": "0", "y0": 0, "x1": 10, "y1": 5},
        {"x0": True, "y0": 0, "x1": 10, "y1": 5},
        {"x0": float("nan"), "y0": 0, "x1": 10, "y1": 5},
        {"x0": float("inf"), "y0": 0, "x1": 10, "y1": 5},
        {"x0": 1, "y0": 0, "x1": 1, "y1": 5},
        {"x0": 0, "y0": 5, "x1": 10, "y1": 5},
        {"x0": 10, "y0": 5, "x1": 0, "y1": 1},
    ],
)
def test_strict_selection_rect_rejects_invalid_geometry(
    rect: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        StrictSelectionRect.model_validate(rect)


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": None, "end": None},
        {"start": 10, "end": 20},
    ],
)
def test_selection_offset_range_accepts_valid_ranges(
    source_offsets: dict[str, object],
) -> None:
    offset_range = SelectionOffsetRange.model_validate(source_offsets)

    assert offset_range.start == source_offsets["start"]
    assert offset_range.end == source_offsets["end"]


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": "10", "end": 20},
        {"start": True, "end": 20},
        {"start": -1, "end": 20},
        {"start": 20, "end": 10},
        {"start": 10, "end": 10},
        {"start": 10, "end": None},
        {"start": None, "end": 20},
        {"start": 10, "end": 20, "extra": 30},
    ],
)
def test_selection_offset_range_rejects_invalid_ranges(
    source_offsets: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        SelectionOffsetRange.model_validate(source_offsets)


@pytest.mark.parametrize("sentence_index", [0, 2])
def test_sentence_index_accepts_valid_non_negative_strict_ints(
    sentence_index: int,
) -> None:
    assert SENTENCE_INDEX_ADAPTER.validate_python(sentence_index) == sentence_index


@pytest.mark.parametrize("sentence_index", ["1", True, 1.0, -1])
def test_sentence_index_rejects_invalid_values(sentence_index: object) -> None:
    with pytest.raises(ValidationError):
        SENTENCE_INDEX_ADAPTER.validate_python(sentence_index)
