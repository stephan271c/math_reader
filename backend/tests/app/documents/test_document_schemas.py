from __future__ import annotations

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
    DocumentStatementLinesCitationTarget,
    DocumentStatementPdfCitationTarget,
)
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex


SENTENCE_INDEX_ADAPTER = TypeAdapter(SentenceIndex)


def _annotation(**overrides: object) -> dict[str, object]:
    native: dict[str, object] = {
        "id": "annotation-1",
        "pageIndex": 0,
        "type": 9,
        "rect": {
            "origin": {"x": 1.0, "y": 2.0},
            "size": {"width": 3.0, "height": 4.0},
        },
    }
    native.update(overrides)
    return {"annotation": native}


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
def test_annotation_snapshot_rejects_unbounded_native_annotation_fields(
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
            _snapshot(deleted_annotation_ids=[annotation["annotation"]["id"]])
        )


@pytest.mark.parametrize("invalid_type", [True, 1.0])
def test_annotation_object_rejects_non_integer_literal_types(
    invalid_type: object,
) -> None:
    with pytest.raises(ValidationError, match="type must be a supported integer"):
        DocumentAnnotationSnapshot.model_validate(
            _snapshot(annotations=[_annotation(type=invalid_type)])
        )


@pytest.mark.parametrize("invalid_version", [True, 1.0])
def test_annotation_snapshot_rejects_non_integer_literal_versions(
    invalid_version: object,
) -> None:
    with pytest.raises(ValidationError, match="version must be an integer"):
        DocumentAnnotationSnapshot.model_validate(_snapshot(version=invalid_version))


def test_annotation_object_accepts_native_subtypes_and_vendor_fields() -> None:
    annotation = _annotation(
        type=1,
        unrotatedRect={
            "origin": {"x": 1.0, "y": 2.0},
            "size": {"width": 3.0, "height": 4.0},
        },
        state="Accepted",
        stateModel="Review",
        name=2,
        icon=-1,
        created="2026-08-03T12:34:56.789Z",
        modified="2026-08-03T08:35:00-04:00",
    )

    snapshot = DocumentAnnotationSnapshot.model_validate(
        _snapshot(annotations=[annotation])
    )
    saved = snapshot.model_dump(mode="json", exclude_none=True)

    saved_annotation = saved["annotations"][0]["annotation"]
    assert saved_annotation == annotation["annotation"]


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
        {"x0": -1e308, "y0": 0, "x1": 1e308, "y1": 5},
        {"x0": 0, "y0": -1e308, "x1": 5, "y1": 1e308},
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
