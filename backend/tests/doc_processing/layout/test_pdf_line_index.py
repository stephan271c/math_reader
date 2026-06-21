from __future__ import annotations

from typing import Any

import pymupdf
import pytest

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfLineIndexBuildError,
    PdfPageMeta,
    _pdf_text_page_line_index,
    build_pdf_line_index,
    build_pdf_page_line_index,
    build_required_pdf_line_index,
)


def _build_document(pages: list[list[str]]) -> pymupdf.Document:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    return document


def _build_pdf_bytes(pages: list[list[str]]) -> bytes:
    document = _build_document(pages)
    try:
        return document.tobytes()
    finally:
        document.close()


def _line_index_payload() -> dict[str, object]:
    return {
        "pages": [{"page_index": 0, "width": 360.0, "height": 400.0}],
        "lines": [
            {
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "global_line_index": 0,
                "bbox_2d": [48.0, 60.0, 180.0, 75.0],
                "text": "Payload line.",
                "norm": "payload line.",
            }
        ],
        "page_to_lines": {"0": [0]},
    }


def _pdf_line(**overrides: object) -> PdfLine:
    values: dict[str, Any] = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": PdfRect.from_bbox([48.0, 60.0, 180.0, 75.0]),
        "text": "Line text.",
        "norm": "line text.",
    }
    values.update(overrides)
    return PdfLine(**values)


def test_build_pdf_page_line_index_returns_page_local_payload_for_text_page() -> None:
    document = _build_document([["First rendered line.", "Second rendered line."]])
    try:
        payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=7,
        )
    finally:
        document.close()

    assert payload.to_payload()["pages"] == [
        {"page_index": 0, "width": 360.0, "height": 400.0}
    ]
    assert payload.page_to_lines == {0: [0, 1]}
    assert [line.text for line in payload.lines] == [
        "First rendered line.",
        "Second rendered line.",
    ]
    assert [line.global_line_index for line in payload.lines] == [7, 8]
    assert all(isinstance(line, PdfLine) for line in payload.lines)
    assert all(isinstance(line.bbox_2d, PdfRect) for line in payload.lines)
    assert all("polygon" not in line.to_payload() for line in payload.lines)
    assert not hasattr(payload.lines[0].bbox_2d, "__getitem__")
    assert next_global_line_index == 9


def test_build_pdf_page_line_index_preserves_global_line_continuity() -> None:
    document = _build_document([["Page zero line."], ["Page one line."]])
    try:
        first_payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=4,
        )
        second_payload, final_global_line_index = build_pdf_page_line_index(
            page_index=1,
            page=document[1],
            global_line_start=next_global_line_index,
        )
    finally:
        document.close()

    assert first_payload.page_to_lines == {0: [0]}
    assert second_payload.page_to_lines == {1: [0]}
    assert first_payload.lines[0].global_line_index == 4
    assert second_payload.lines[0].global_line_index == 5
    assert final_global_line_index == 6


def test_build_pdf_page_line_index_returns_valid_payload_for_blank_page() -> None:
    document = _build_document([[]])
    try:
        payload, next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=11,
        )
    finally:
        document.close()

    assert payload.to_payload()["pages"] == [
        {"page_index": 0, "width": 360.0, "height": 400.0}
    ]
    assert payload.lines == []
    assert payload.page_to_lines == {0: []}
    assert next_global_line_index == 11


@pytest.mark.parametrize("source_pdf", [b""])
def test_build_pdf_line_index_rejects_invalid_source_pdf(
    source_pdf: bytes,
) -> None:
    with pytest.raises(PdfLineIndexBuildError, match="source_pdf"):
        build_pdf_line_index(source_pdf)


def test_build_pdf_line_index_rejects_unreadable_source_pdf() -> None:
    with pytest.raises(PdfLineIndexBuildError, match="opened as a PDF"):
        build_pdf_line_index(b"not a pdf")


def test_build_pdf_line_index_builds_full_document_payload() -> None:
    line_index = build_pdf_line_index(
        _build_pdf_bytes([["Page zero line."], ["Page one line."]])
    )

    assert [page.page_index for page in line_index.pages] == [0, 1]
    assert [line.global_line_index for line in line_index.lines] == [0, 1]
    assert line_index.page_to_lines == {0: [0], 1: [1]}


@pytest.mark.parametrize("source_pdf", [None, b"", "not bytes"])
def test_build_required_pdf_line_index_rejects_invalid_source_pdf(
    source_pdf: object,
) -> None:
    with pytest.raises(PdfLineIndexBuildError, match="source_pdf"):
        build_required_pdf_line_index(source_pdf)  # type: ignore[arg-type]


def test_build_required_pdf_line_index_rejects_unreadable_source_pdf() -> None:
    with pytest.raises(PdfLineIndexBuildError, match="opened as a PDF"):
        build_required_pdf_line_index(b"not a pdf")


def test_pdf_text_page_line_index_preserves_whitespace_spans() -> None:
    page_dict = {
        "blocks": [
            {
                "type": 0,
                "number": 0,
                "lines": [
                    {
                        "number": 0,
                        "spans": [
                            {"text": "violet", "bbox": [10, 20, 50, 30]},
                            {"text": " ", "bbox": [50, 20, 54, 30]},
                            {"text": "glims", "bbox": [54, 20, 70, 30]},
                            {"text": " ", "bbox": [70, 20, 74, 30]},
                            {"text": "shimmer", "bbox": [74, 20, 96, 30]},
                        ],
                    }
                ],
            }
        ]
    }

    line_index, next_global_line_index = _pdf_text_page_line_index(
        page_index=0,
        page_width=360.0,
        page_height=400.0,
        page_dict=page_dict,
        global_line_start=0,
    )

    assert line_index.lines[0].text == "violet glims shimmer"
    assert line_index.lines[0].bbox_2d.to_list() == [10.0, 20.0, 96.0, 30.0]
    assert next_global_line_index == 1


def test_pdf_line_index_payload_boundary_parses_to_canonical_lines() -> None:
    document = _build_document([["Payload boundary line."]])
    try:
        payload, _next_global_line_index = build_pdf_page_line_index(
            page_index=0,
            page=document[0],
            global_line_start=0,
        )
    finally:
        document.close()

    parsed = PdfLineIndex.from_payload(payload.to_payload())

    assert isinstance(parsed.lines[0], PdfLine)
    assert isinstance(parsed.lines[0].bbox_2d, PdfRect)
    assert parsed.lines[0].text == "Payload boundary line."


def test_pdf_line_index_payload_boundary_accepts_json_string_page_keys() -> None:
    parsed = PdfLineIndex.from_payload(_line_index_payload())

    assert parsed.page_to_lines == {0: [0]}


@pytest.mark.parametrize(
    ("field_name", "value", "match"),
    [
        ("page_index", True, "page_index"),
        ("width", True, "page metadata"),
        ("width", "360", "page metadata"),
        ("height", False, "page metadata"),
        ("height", None, "page metadata"),
    ],
)
def test_pdf_page_meta_rejects_invalid_direct_constructor_values(
    field_name: str,
    value: object,
    match: str,
) -> None:
    values: dict[str, object] = {
        "page_index": 0,
        "width": 360.0,
        "height": 400.0,
    }
    values[field_name] = value

    with pytest.raises(ValueError, match=match):
        PdfPageMeta(**values)


def test_pdf_page_meta_direct_constructor_normalizes_dimensions_to_float() -> None:
    page = PdfPageMeta(page_index=0, width=360, height=400)

    assert page.width == 360.0
    assert page.height == 400.0
    assert isinstance(page.width, float)
    assert isinstance(page.height, float)


@pytest.mark.parametrize(
    ("field_name", "value", "match"),
    [
        ("page_index", True, "page_index"),
        ("block_index", "0", "block_index"),
        ("line_index", None, "line_index"),
        ("global_line_index", False, "global_line_index"),
        ("bbox_2d", [0, 1, 2, 3], "bbox_2d"),
        ("text", None, "text"),
        ("norm", None, "norm"),
    ],
)
def test_pdf_line_rejects_invalid_direct_constructor_values(
    field_name: str,
    value: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _pdf_line(**{field_name: value})


def test_pdf_line_index_rejects_duplicate_global_line_indices() -> None:
    lines = [
        _pdf_line(global_line_index=0),
        _pdf_line(line_index=1, global_line_index=0),
    ]

    with pytest.raises(ValueError, match="duplicate global_line_index"):
        PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=360.0, height=400.0)],
            lines=lines,
            page_to_lines={0: [0, 1]},
        )


def test_pdf_line_index_direct_constructor_rejects_mismatched_page_to_lines() -> None:
    with pytest.raises(ValueError, match="must match lines"):
        PdfLineIndex(
            pages=[PdfPageMeta(page_index=0, width=360.0, height=400.0)],
            lines=[_pdf_line()],
            page_to_lines={0: []},
        )


@pytest.mark.parametrize("page_key", [True, 0.0, "0.0", "page-0"])
def test_pdf_line_index_payload_boundary_rejects_non_integral_page_keys(
    page_key: object,
) -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {page_key: [0]}

    with pytest.raises(ValueError, match="page_to_lines page index"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_unknown_page_keys() -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {"1": []}

    with pytest.raises(ValueError, match="unknown page"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_duplicate_page_mappings() -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {"0": [0], 0: [0]}

    with pytest.raises(ValueError, match="duplicate page mappings"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_missing_page_mappings() -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {}

    with pytest.raises(ValueError, match="must match pages"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_omitted_line_ids() -> None:
    payload = _line_index_payload()
    payload["lines"] = [
        payload["lines"][0],
        {
            "page_index": 0,
            "block_index": 0,
            "line_index": 1,
            "global_line_index": 1,
            "bbox_2d": [48.0, 80.0, 180.0, 95.0],
            "text": "Omitted line.",
            "norm": "omitted line.",
        },
    ]
    payload["page_to_lines"] = {"0": [0]}

    with pytest.raises(ValueError, match="must match lines"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_duplicate_line_ids() -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {"0": [0, 0]}

    with pytest.raises(ValueError, match="must match lines"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_line_with_unknown_page() -> None:
    payload = _line_index_payload()
    payload["lines"] = [
        {
            "page_index": 1,
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
            "bbox_2d": [48.0, 60.0, 180.0, 75.0],
            "text": "Unknown page line.",
            "norm": "unknown page line.",
        }
    ]
    payload["page_to_lines"] = {"0": []}

    with pytest.raises(ValueError, match="line references an unknown page"):
        PdfLineIndex.from_payload(payload)


@pytest.mark.parametrize("line_id", [-1, 1])
def test_pdf_line_index_payload_boundary_rejects_out_of_range_line_ids(
    line_id: int,
) -> None:
    payload = _line_index_payload()
    payload["page_to_lines"] = {"0": [line_id]}

    with pytest.raises(ValueError, match="unknown line"):
        PdfLineIndex.from_payload(payload)


def test_pdf_line_index_payload_boundary_rejects_cross_page_line_mappings() -> None:
    payload = _line_index_payload()
    payload["pages"] = [
        {"page_index": 0, "width": 360.0, "height": 400.0},
        {"page_index": 1, "width": 360.0, "height": 400.0},
    ]
    payload["page_to_lines"] = {"0": [], "1": [0]}

    with pytest.raises(ValueError, match="another page"):
        PdfLineIndex.from_payload(payload)
