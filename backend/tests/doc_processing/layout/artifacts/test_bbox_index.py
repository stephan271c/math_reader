from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

import pytest

from doc_processing.layout.artifacts.bbox_index import (
    GEOMETRY_OCR_NORMALIZATION_PROFILE_ID,
    STATEMENT_OCR_NORMALIZATION_PROFILE_ID,
    OcrPageMarkdownSpan,
    block_positions_for_markdown_span,
    build_document_statement_bbox_index,
    build_selection_page_geometry_bbox_index,
    is_equation_like_bbox_block,
    is_formula_classified_bbox_block,
    prepare_statement_bbox_windows,
    project_ocr_pages_to_markdown_spans,
)
from doc_processing.layout.artifacts.ocr_blocks import (
    iter_ocr_page_blocks,
    iter_ocr_page_blocks_for_page,
    parse_external_ocr_blocks_payload,
    retained_ocr_block_starts_by_page,
)
from doc_processing.layout.artifacts.pdf_line_index import normalize_geometry_match_text
from doc_processing.latex_utils.statements.normalization import normalize_statement_text


def _block(
    *,
    index: int = 0,
    label: str = "text",
    native_label: str = "paragraph",
    content: str | None = "Block text.",
    bbox_2d: list[int] | None = None,
    polygon: list[list[int]] | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox_2d or [1, 2, 3, 4],
        "polygon": polygon or [[1, 2], [3, 2], [3, 4], [1, 4]],
        "content": content,
    }


def test_document_statement_bbox_index_uses_document_positions() -> None:
    payload = [
        [
            _block(index=0, content=""),
            _block(index=7, content="Theorem A."),
            _block(index=8, label="image", native_label="figure", content=None),
        ],
        [
            _block(index=0, label="formula", content="\\tag{2.1} x = y"),
        ],
        [],
    ]

    index = build_document_statement_bbox_index("doc-1", payload)

    assert index["mode"] == "document"
    assert [block["global_block_index"] for block in index["blocks"]] == [0, 1]
    assert [block["block_index"] for block in index["blocks"]] == [7, 0]
    assert [block["page_block_seq"] for block in index["blocks"]] == [1, 0]
    assert index["page_to_blocks"] == {0: [0], 1: [1]}
    assert index["block_position_in_page"] == {0: 0, 1: 0}
    assert index["tag_to_blocks"] == {"2.1": [1]}
    assert {block["normalization_profile_id"] for block in index["blocks"]} == {
        STATEMENT_OCR_NORMALIZATION_PROFILE_ID
    }


def test_document_bbox_index_maps_markdown_offsets_across_provider_gaps() -> None:
    first = "Theorem 1."
    second = "Its conclusion."
    third = "Next page."
    image_gap = "![Image 0-0](imgs/cropped_page0_idx0.jpg)"
    markdown = f"{first}\n\n{image_gap}\n\n{second}\n\n{third}"
    payload = [
        [
            _block(index=0, content=first),
            _block(index=1, label="image", native_label="figure", content=None),
            _block(index=2, content=second),
        ],
        [_block(index=0, content=third)],
    ]

    index = build_document_statement_bbox_index(
        "doc-1",
        payload,
        markdown_text=markdown,
    )

    assert [
        (span.global_block_index, span.page_index, span.start, span.end)
        for span in index["markdown_block_spans"]
    ] == [
        (0, 0, markdown.index(first), markdown.index(first) + len(first)),
        (1, 0, markdown.index(second), markdown.index(second) + len(second)),
        (2, 1, markdown.index(third), markdown.index(third) + len(third)),
    ]
    assert {span.match_strategy for span in index["markdown_block_spans"]} == {"direct"}
    assert block_positions_for_markdown_span(
        index,
        start=markdown.index(first),
        end=markdown.index(second) + len(second),
    ) == (0, 1)
    assert block_positions_for_markdown_span(
        index,
        start=markdown.index(third),
        end=len(markdown),
    ) == (2,)


def test_document_bbox_index_projects_mapped_blocks_to_page_markdown_spans() -> None:
    first = "Page zero first."
    last = "Page zero last."
    provider_gap = "![Provider-only image](image.png)"
    page_two = "Page two."
    markdown = f"{first}\n\n{provider_gap}\n\n{last}\n\n{page_two}"
    payload = [
        [_block(index=0, content=first), _block(index=1, content=last)],
        [_block(index=0, content="Unmapped page one.")],
        [_block(index=0, content=page_two)],
    ]
    index = build_document_statement_bbox_index(
        "doc-1",
        payload,
        markdown_text=markdown,
    )

    assert project_ocr_pages_to_markdown_spans(index) == (
        OcrPageMarkdownSpan(
            page_index=0,
            start=markdown.index(first),
            end=markdown.index(last) + len(last),
        ),
        OcrPageMarkdownSpan(
            page_index=2,
            start=markdown.index(page_two),
            end=len(markdown),
        ),
    )


def test_ocr_page_markdown_span_validates_indices_and_bounds() -> None:
    with pytest.raises(ValueError, match="nonnegative page index"):
        OcrPageMarkdownSpan(page_index=-1, start=0, end=1)
    with pytest.raises(ValueError, match="0 <= start < end"):
        OcrPageMarkdownSpan(page_index=0, start=1, end=1)


def test_document_bbox_index_prepares_statement_windows_lazily_once() -> None:
    payload = [
        [_block(index=index, content=f"page zero block {index}") for index in range(4)],
        [_block(index=index, content=f"page one block {index}") for index in range(2)],
    ]

    index = build_document_statement_bbox_index("doc-1", payload)

    assert index["statement_windows_by_span"] == {}
    assert index["statement_window_by_positions"] == {}
    assert index["statement_window_views"] == {}

    first = prepare_statement_bbox_windows(index, max_block_span=3)

    assert len(first) == 12
    assert {window.normalization_profile_id for window in first} == {
        STATEMENT_OCR_NORMALIZATION_PROFILE_ID
    }
    assert index["statement_windows_by_span"][1][0].norm == index["blocks"][0]["norm"]
    assert index["statement_windows_by_span"][2][0].norm == normalize_statement_text(
        "page zero block 0\npage zero block 1"
    )

    second = prepare_statement_bbox_windows(index, max_block_span=3)

    assert first is second
    assert index["statement_window_views"][3] is first
    assert set(index["statement_windows_by_span"]) == {1, 2, 3}
    assert len(index["statement_window_by_positions"]) == 12


def test_selection_page_geometry_bbox_index_keeps_local_positions() -> None:
    payload = [
        [
            _block(index=0, content="first"),
            _block(index=1, content=""),
            _block(index=2, content="second"),
        ],
        [
            _block(index=9, content="alpha + beta"),
            _block(index=10, content="   "),
            _block(index=11, content="gamma"),
        ],
    ]

    index = build_selection_page_geometry_bbox_index(
        "doc-1",
        payload,
        page_index=1,
    )

    assert index["mode"] == "page_local"
    assert len(index["blocks"]) == 2
    assert [block["global_block_index"] for block in index["blocks"]] == [2, 3]
    assert [block["block_index"] for block in index["blocks"]] == [9, 11]
    assert index["page_to_blocks"] == {1: [0, 1]}
    assert index["block_position_in_page"] == {2: 0, 3: 1}
    assert index["blocks"][0]["norm"] == normalize_geometry_match_text("alpha + beta")
    assert {block["normalization_profile_id"] for block in index["blocks"]} == {
        GEOMETRY_OCR_NORMALIZATION_PROFILE_ID
    }


def test_selection_page_geometry_bbox_index_empty_for_out_of_range_page() -> None:
    payload = [[_block(index=0, content="retained")]]

    empty_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        payload,
        page_index=3,
    )

    assert empty_index["blocks"] == []
    assert empty_index["page_to_blocks"] == {3: []}
    assert empty_index["mode"] == "page_local"


def test_selection_page_geometry_bbox_index_empty_for_negative_page() -> None:
    payload = [[_block(index=0, content="retained")]]

    empty_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        payload,
        page_index=-1,
    )

    assert empty_index["blocks"] == []
    assert empty_index["page_to_blocks"] == {-1: []}
    assert empty_index["mode"] == "page_local"


def test_iter_ocr_page_blocks_exposes_canonical_payload_assumptions() -> None:
    payload = [
        [
            _block(index=11, content="  "),
            _block(index=12, content="kept"),
            _block(index=13, content="fallback"),
            _block(index=14, label="image", native_label="figure", content=None),
        ]
    ]

    page_blocks = list(iter_ocr_page_blocks(payload))

    assert [(item.page_index, item.page_block_seq) for item in page_blocks] == [
        (0, 1),
        (0, 2),
    ]
    assert [item.block_index for item in page_blocks] == [12, 13]
    assert [item.content for item in page_blocks] == ["kept", "fallback"]


def test_page_scoped_ocr_iterator_preserves_document_page_index() -> None:
    page = [
        _block(index=11, content=""),
        _block(index=12, content="kept"),
        _block(index=13, label="image", native_label="figure", content=None),
        _block(index=14, content="  "),
        _block(index=15, content="also kept"),
    ]

    page_blocks = list(iter_ocr_page_blocks_for_page(page, page_index=4))

    assert [(item.page_index, item.page_block_seq) for item in page_blocks] == [
        (4, 1),
        (4, 4),
    ]
    assert [item.block_index for item in page_blocks] == [12, 15]


def test_retained_ocr_block_starts_ignore_image_and_blank_blocks() -> None:
    payload = [
        [
            _block(index=0, content=""),
            _block(index=1, content="page zero"),
            _block(index=2, label="image", native_label="figure", content=None),
        ],
        [
            _block(index=3, content="   "),
            _block(index=4, label="formula", content="x = y"),
            _block(index=5, content="page one"),
        ],
        [
            _block(index=6, label="image", native_label="figure", content=None),
        ],
    ]

    assert retained_ocr_block_starts_by_page(payload) == [0, 1, 3]


def test_document_and_selection_builders_expose_distinct_index_domains() -> None:
    payload = [
        [_block(index=0, content="page zero")],
        [_block(index=5, label="formula", content="\\tag{3.4} page one")],
    ]

    document_index = build_document_statement_bbox_index("doc-1", payload)
    selection_index = build_selection_page_geometry_bbox_index(
        "doc-1",
        payload,
        page_index=1,
    )

    assert document_index["mode"] == "document"
    assert document_index["page_to_blocks"] == {0: [0], 1: [1]}
    assert document_index["tag_to_blocks"] == {"3.4": [1]}
    assert selection_index["mode"] == "page_local"
    assert selection_index["page_to_blocks"] == {1: [0]}
    assert [block["global_block_index"] for block in selection_index["blocks"]] == [1]


def test_is_equation_like_bbox_block_uses_label_native_label_and_content() -> None:
    assert is_equation_like_bbox_block(
        _block(label="formula", content="Displayed expression."),
    )
    assert is_equation_like_bbox_block(
        _block(native_label="Equation", content="Displayed expression."),
    )
    assert is_equation_like_bbox_block(
        _block(content="plain text with x + y"),
    )
    assert not is_equation_like_bbox_block(
        _block(content="plain theorem text"),
    )
    assert not is_equation_like_bbox_block(
        _block(content="ordinary hyphenated prose (4)"),
    )
    assert is_formula_classified_bbox_block(
        _block(label="formula", content="Displayed expression."),
    )
    assert is_formula_classified_bbox_block(
        _block(native_label="Equation", content="Displayed expression."),
    )
    assert not is_formula_classified_bbox_block(
        _block(content="mathy prose x = y mentioning (4)"),
    )


def test_simple_parenthetical_is_indexed_only_in_equation_like_geometry() -> None:
    index = build_document_statement_bbox_index(
        "doc-1",
        [
            [
                _block(index=0, content="ordinary prose (4)"),
                _block(index=1, content="ordinary hyphenated prose (4)"),
                _block(index=2, label="formula", content="x = y \\quad (4)"),
                _block(index=3, label="formula", content=r"x = y \tag*{4}"),
            ]
        ],
    )

    assert index["paren_eq_to_blocks"] == {"4": [2]}
    assert index["tag_to_blocks"] == {"4": [3]}


def test_parse_external_ocr_blocks_payload_accepts_text_and_image_blocks() -> None:
    payload = [
        [
            _block(index=0, label="text", content="Text."),
            _block(index=1, label="table", content="| a |"),
            _block(index=2, label="image", native_label="figure", content=None),
        ]
    ]

    parsed = parse_external_ocr_blocks_payload(payload)

    assert parsed == payload
    assert parsed is not payload
    assert parsed[0][0] is not payload[0][0]


def test_parse_external_ocr_blocks_payload_normalizes_admitted_text_once() -> None:
    payload = [
        [
            _block(
                native_label="para\x00graph",
                content="Text\x00 content.",
            )
        ]
    ]
    normalized: list[str] = []

    def strip_nuls(value: str) -> str:
        normalized.append(value)
        return value.replace("\x00", "")

    parsed = parse_external_ocr_blocks_payload(
        payload,
        normalize_text=strip_nuls,
    )

    assert normalized == ["para\x00graph", "Text\x00 content."]
    assert parsed == [[_block(native_label="paragraph", content="Text content.")]]
    assert payload == [
        [_block(native_label="para\x00graph", content="Text\x00 content.")]
    ]


def test_parse_external_ocr_blocks_payload_does_not_normalize_schema() -> None:
    block = _block(label="te\x00xt")

    with pytest.raises(ValueError, match="label has unsupported value"):
        parse_external_ocr_blocks_payload(
            [[block]],
            normalize_text=lambda value: value.replace("\x00", ""),
        )


def test_parse_external_ocr_blocks_payload_discards_known_provider_keys() -> None:
    block = _block(label="image", native_label="figure", content=None)
    block["image_path"] = "imgs/crop.jpg"

    parsed = parse_external_ocr_blocks_payload(
        [[block]],
        discard_block_keys={"image_path"},
    )

    assert parsed == [[_block(label="image", native_label="figure", content=None)]]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"pages": []}, "OCR payload must be a list of pages; got dict"),
        (["not-a-page"], "OCR page [0] must be a list of blocks; got str"),
        ([[object()]], "OCR block [0][0] must be a dict; got object"),
    ],
)
def test_parse_external_ocr_blocks_payload_rejects_bad_container_shapes(
    payload: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_external_ocr_blocks_payload(payload)


def test_parse_external_ocr_blocks_payload_rejects_missing_and_extra_keys() -> None:
    missing_polygon = _block()
    del missing_polygon["polygon"]

    with pytest.raises(
        ValueError,
        match=r"OCR block \[0\]\[0\] missing keys: \['polygon'\]",
    ):
        parse_external_ocr_blocks_payload([[missing_polygon]])

    extra_key = _block()
    extra_key["confidence"] = 1

    with pytest.raises(
        ValueError,
        match=r"OCR block \[0\]\[0\] has extra keys: \['confidence'\]",
    ):
        parse_external_ocr_blocks_payload([[extra_key]])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("index", True, r"OCR block \[0\]\[0\]\.index must be an integer"),
        (
            "label",
            "equation",
            r"OCR block \[0\]\[0\]\.label has unsupported value: 'equation'",
        ),
        (
            "native_label",
            None,
            r"OCR block \[0\]\[0\]\.native_label must be a string",
        ),
        (
            "content",
            None,
            r"OCR block \[0\]\[0\]\.content must be a string for 'text' blocks",
        ),
    ],
)
def test_parse_external_ocr_blocks_payload_rejects_bad_scalar_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    block = _block()
    block[field] = value

    with pytest.raises(ValueError, match=message):
        parse_external_ocr_blocks_payload([[block]])


def test_parse_external_ocr_blocks_payload_rejects_image_content() -> None:
    block = _block(label="image", native_label="figure", content="not-none")

    with pytest.raises(
        ValueError,
        match=r"OCR block \[0\]\[0\]\.content must be None for image blocks",
    ):
        parse_external_ocr_blocks_payload([[block]])


@pytest.mark.parametrize(
    ("bbox_2d", "message"),
    [
        ([1, 2, 3], r"bbox_2d must contain exactly 4 integer coordinates"),
        ([1, 2, True, 4], r"bbox_2d must contain exactly 4 integer coordinates"),
    ],
)
def test_parse_external_ocr_blocks_payload_rejects_bad_bbox(
    bbox_2d: object,
    message: str,
) -> None:
    block = _block(bbox_2d=deepcopy(bbox_2d))

    with pytest.raises(ValueError, match=message):
        parse_external_ocr_blocks_payload([[block]])


@pytest.mark.parametrize(
    ("polygon", "message"),
    [
        (
            [[1, 2], [3, 4], [5, 6]],
            r"polygon must contain at least 4 points",
        ),
        (
            [[1, 2], [3, 4], [5, 6], [7]],
            r"polygon\[3\] must contain exactly 2 integer coordinates",
        ),
        (
            [[1, 2], [3, 4], [5, 6], [True, 8]],
            r"polygon\[3\]\[0\] must be an integer",
        ),
    ],
)
def test_parse_external_ocr_blocks_payload_rejects_bad_polygon(
    polygon: object,
    message: str,
) -> None:
    block = _block(polygon=deepcopy(polygon))

    with pytest.raises(ValueError, match=message):
        parse_external_ocr_blocks_payload([[block]])
