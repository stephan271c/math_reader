from __future__ import annotations

import json
import math

import pytest
from pydantic import TypeAdapter, ValidationError

from app.documents.schemas import (
    DOCUMENT_ANNOTATION_MAX_COUNT,
    DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION,
    DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES,
    DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    CitationRegionRead,
    DocumentAnnotationSnapshot,
    DocumentStatementCitationTargetRead,
    SaveDocumentAnnotationsRequest,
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


def _serialized_snapshot_size(snapshot: dict[str, object]) -> int:
    """Measure the UTF-8 JSON request bytes independently of the schema."""
    return len(
        json.dumps(
            snapshot,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _snapshot_with_serialized_size(
    target_bytes: int,
    *,
    text_unit: str,
) -> dict[str, object]:
    """Build a valid snapshot whose compact UTF-8 encoding has an exact size."""
    unit_bytes = len(text_unit.encode("utf-8"))
    snapshot = _snapshot()
    annotation = snapshot["annotations"][0]
    assert isinstance(annotation, dict)
    native = annotation["annotation"]
    assert isinstance(native, dict)

    remaining_bytes = target_bytes - _serialized_snapshot_size(snapshot)
    # Fixed-width keys keep each field's compact-JSON framing cost identical.
    field_overhead = len(b',"field-0000":""')
    field_capacity = DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH * unit_bytes
    field_count = math.ceil(remaining_bytes / (field_capacity + field_overhead))
    text_bytes = remaining_bytes - (field_count * field_overhead)
    assert 0 <= text_bytes <= field_count * field_capacity

    for index in range(field_count):
        field_bytes = min(text_bytes, field_capacity)
        unit_count, ascii_padding = divmod(field_bytes, unit_bytes)
        assert unit_count + ascii_padding <= DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH
        native[f"field-{index:04d}"] = (text_unit * unit_count) + ("x" * ascii_padding)
        text_bytes -= field_bytes

    assert text_bytes == 0
    assert _serialized_snapshot_size(snapshot) == target_bytes
    return snapshot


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


@pytest.mark.parametrize("text_unit", ["x", "é"], ids=["one-byte", "multibyte"])
def test_annotation_snapshot_accepts_utf8_payload_immediately_below_maximum(
    text_unit: str,
) -> None:
    payload = _snapshot_with_serialized_size(
        DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES - 1,
        text_unit=text_unit,
    )

    snapshot = DocumentAnnotationSnapshot.model_validate(payload)

    assert _serialized_snapshot_size(
        snapshot.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    ) == (DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES - 1)


@pytest.mark.parametrize("text_unit", ["x", "é"], ids=["one-byte", "multibyte"])
def test_annotation_snapshot_rejects_utf8_payload_immediately_above_maximum(
    text_unit: str,
) -> None:
    payload = _snapshot_with_serialized_size(
        DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES + 1,
        text_unit=text_unit,
    )

    with pytest.raises(ValidationError, match="maximum size"):
        DocumentAnnotationSnapshot.model_validate(payload)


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
    return {
        "page_index": index,
        "rect": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
    }


def test_statement_citation_target_rejects_more_than_64_regions() -> None:
    with pytest.raises(ValidationError):
        DocumentStatementCitationTargetRead.model_validate(
            {
                "document_id": "00000000-0000-0000-0000-000000000001",
                "statement_index": 1,
                "name": "Theorem 1",
                "regions": [_region(index) for index in range(65)],
            }
        )


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": -1, "rect": {"x0": 0, "y0": 0, "x1": 1, "y1": 1}},
        {"page_index": 1, "rect": {"x0": 0, "y0": 0, "x1": 0, "y1": 1}},
        {
            "page_index": 1,
            "rect": {"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            "kind": "pdf",
        },
        {
            "page_index": 1,
            "rect": {"x0": 0, "y0": 0, "x1": 1, "y1": 1, "legacy": True},
        },
    ],
)
def test_citation_region_rejects_invalid_or_legacy_geometry(
    region: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        CitationRegionRead.model_validate(region)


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
