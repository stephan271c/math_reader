from __future__ import annotations

from copy import deepcopy

import pytest

from app.ingestion.ocr_providers.mineru import normalize_mineru_output
from app.ingestion.ocr_providers.mineru_runtime import MineruRuntimeError
from tests.app.ingestion.mineru_provider_scenarios import (
    _block,
    _paired_semantics_fixture,
    _spans,
    _text,
    assert_canonical_blocks_follow_markdown_order,
)


def test_v2_maps_paired_markdown_semantics_and_preserves_canonical_shape() -> None:
    markdown, payload = _paired_semantics_fixture()

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
    )

    assert result.content.markdown == markdown.replace(
        "![](images/image.png)  \n", "\n"
    ).replace("![](./images/chart.png)\n", "\n")
    assert result.content.copy_blocks()[1] == []
    assert [block["index"] for block in result.content.copy_blocks()[0]] == list(
        range(8)
    )
    assert [
        (block["label"], block["native_label"], block["content"])
        for block in result.content.copy_blocks()[0]
    ] == [
        ("text", "title", "# Title"),
        (
            "text",
            "paragraph",
            "left $x_y$ and [source](https://example.test)",
        ),
        ("text", "list", "\\- first\\_name\\*  \nsecond"),
        ("text", "index", "reference one\n\nreference two"),
        ("formula", "equation_interline", "$$\nz = 1\n$$"),
        ("table", "table", "<table><tr><td>A</td></tr></table>"),
        ("text", "code", "```python\nspecial_op = 1\n```"),
        (
            "text",
            "algorithm",
            '<div class="mineru-algorithm" '
            'style="white-space: pre-wrap; font-family:monospace;">\n'
            "step $n_1 &gt; 0$\n</div>",
        ),
    ]
    assert "Table caption" in result.content.markdown
    assert "Code caption\n\n" in result.content.markdown
    assert "\n\nCode note" in result.content.markdown
    assert "Image caption" in result.content.markdown
    assert "Chart  \ncaption" in result.content.markdown
    assert result.content.copy_blocks()[0][0]["bbox_2d"] == [11, 21, 301, 61]
    assert result.content.copy_blocks()[0][0]["polygon"] == [
        [11, 21],
        [301, 21],
        [301, 61],
        [11, 61],
    ]
    assert_canonical_blocks_follow_markdown_order(
        markdown=result.content.markdown,
        pages=result.content.copy_blocks(),
    )


def test_normalization_removes_only_temporary_image_lines_and_nuls() -> None:
    markdown = (
        "before\x00\r\n"
        "![](images/temp.png)\r\n"
        "[kept](images/not-image-only.png)\r\n"
        "![](https://example.test/image.png)\r\n"
        "inline ![](images/inline.png) stays\r\n"
        "after\r\n"
    )
    raw_text_span = _text("before\x00")
    payload = [
        [
            _block(
                "paragraph",
                _spans("paragraph_content", raw_text_span),
            ),
            _block(
                "paragraph",
                _spans("paragraph_content", _text("after")),
            ),
        ]
    ]

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
    )

    assert "\x00" not in result.content.markdown
    assert "![](images/temp.png)" not in result.content.markdown
    assert "[kept](images/not-image-only.png)\r\n" in result.content.markdown
    assert "![](https://example.test/image.png)\r\n" in result.content.markdown
    assert "inline ![](images/inline.png) stays\r\n" in result.content.markdown
    assert result.content.copy_blocks()[0][0]["content"] == "before"
    assert raw_text_span["content"] == "before\x00"


def test_provider_neutral_math_normalization_keeps_mineru_blocks_in_order() -> None:
    source = r"Before $\mathbb { C }$ . Then $x _ { 1 }$ ."

    result = normalize_mineru_output(
        markdown=source,
        content_list=[
            [
                _block(
                    "paragraph",
                    _spans(
                        "paragraph_content",
                        _text("Before "),
                        {"type": "equation_inline", "content": r"\mathbb { C }"},
                        _text(". Then "),
                        {"type": "equation_inline", "content": "x _ { 1 }"},
                        _text("."),
                    ),
                )
            ]
        ],
    )

    assert result.content.markdown == r"Before $\mathbb{C}$ . Then $x_{1}$ ."
    assert result.content.copy_blocks()[0][0]["content"] == result.content.markdown
    assert_canonical_blocks_follow_markdown_order(
        markdown=result.content.markdown,
        pages=result.content.copy_blocks(),
    )


@pytest.mark.parametrize("marker", ["-", "+"])
def test_text_span_marker_after_inline_equation_is_not_escaped(marker: str) -> None:
    markdown = f"prefix $x$ {marker} continuation"

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                _block(
                    "paragraph",
                    _spans(
                        "paragraph_content",
                        _text("prefix "),
                        {"type": "equation_inline", "content": "x"},
                        _text(f"{marker} continuation"),
                    ),
                )
            ]
        ],
    )

    assert result.content.copy_blocks()[0][0]["content"] == markdown


@pytest.mark.parametrize("marker", ["-", "+"])
def test_text_span_marker_at_paragraph_line_start_remains_escaped(
    marker: str,
) -> None:
    markdown = f"\\{marker} list-like prose"

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                _block(
                    "paragraph",
                    _spans(
                        "paragraph_content",
                        _text(f"{marker} list-like prose"),
                    ),
                )
            ]
        ],
    )

    assert result.content.copy_blocks()[0][0]["content"] == markdown


def test_nuls_are_removed_only_from_admitted_textual_members() -> None:
    markdown = (
        "pl\x00ain\n\n"
        "$x\x00_y$\n\n"
        "[lab\x00el](https://exa\x00mple.test)\n\n"
        "$$\nz\x00 = 1\n$$\n\n"
        "```py\x00thon\nprint\x00(1)\n```\n\n"
        "<ta\x00ble><tr><td>A</td></tr></table>\n\n"
        "recognized\x00 image"
    )
    payload = [
        [
            _block("paragraph", _spans("paragraph_content", _text("pl\x00ain"))),
            _block(
                "paragraph",
                _spans(
                    "paragraph_content",
                    {"type": "equation_inline", "content": "x\x00_y"},
                ),
            ),
            _block(
                "paragraph",
                _spans(
                    "paragraph_content",
                    {
                        "type": "hyperlink",
                        "content": "lab\x00el",
                        "url": "https://exa\x00mple.test",
                    },
                ),
            ),
            _block(
                "equation_interline",
                {"math_content": "z\x00 = 1", "math_type": "latex"},
            ),
            _block(
                "code",
                {
                    "code_content": [_text("print\x00(1)")],
                    "code_language": "py\x00thon",
                },
            ),
            _block(
                "table",
                {"html": "<ta\x00ble><tr><td>A</td></tr></table>"},
            ),
            _block("image", {"content": "recognized\x00 image"}),
        ]
    ]
    original_payload = deepcopy(payload)

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
    )

    assert "\x00" not in result.content.markdown
    assert all(
        "\x00" not in block["content"] for block in result.content.copy_blocks()[0]
    )
    assert payload == original_payload


def test_normalization_does_not_traverse_ignored_subtrees() -> None:
    class TraversalRejectingDict(dict[str, object]):
        def items(self):
            raise AssertionError("ignored provider subtree was traversed")

    ignored = TraversalRejectingDict({"opaque": "ignored\x00value"})
    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [
                _block("page_header", ignored),
                {
                    **_block(
                        "paragraph",
                        _spans("paragraph_content", _text("body")),
                    ),
                    "future": ignored,
                },
            ]
        ],
    )

    assert result.content.copy_blocks()[0][0]["content"] == "body"
    assert ignored["opaque"] == "ignored\x00value"


@pytest.mark.parametrize(
    "native_label",
    ["page_header", "page_footer", "page_number", "page_aside_text", "page_footnote"],
)
def test_known_decorations_are_discarded_by_explicit_policy(
    native_label: str,
) -> None:
    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [
                _block(native_label, {"opaque_provider_fields": []}),
                _block(
                    "paragraph",
                    _spans("paragraph_content", _text("body")),
                ),
            ]
        ],
    )

    assert [block["native_label"] for block in result.content.copy_blocks()[0]] == [
        "paragraph"
    ]


def test_unknown_v2_block_type_fails_with_source_context() -> None:
    with pytest.raises(
        MineruRuntimeError,
        match=r"block \[0\]\[0\]\.type has unsupported value: 'future_block'",
    ):
        normalize_mineru_output(
            markdown="body",
            content_list=[[_block("future_block", {})]],
        )


def test_unknown_v2_span_type_fails_with_span_context() -> None:
    with pytest.raises(
        MineruRuntimeError,
        match=r"paragraph_content\[0\]\.type has unsupported value: 'future_token'",
    ):
        normalize_mineru_output(
            markdown="body",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans(
                            "paragraph_content",
                            {"type": "future_token", "content": "body"},
                        ),
                    )
                ]
            ],
        )


def test_unknown_nested_span_type_fails_even_when_hyperlink_parent_is_blank() -> None:
    with pytest.raises(MineruRuntimeError, match=r"children\[0\].*future_span"):
        normalize_mineru_output(
            markdown="kept",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans(
                            "paragraph_content",
                            {
                                "type": "hyperlink",
                                "content": "",
                                "url": "https://example.test",
                                "children": [
                                    {"type": "future_span", "content": "kept"}
                                ],
                            },
                        ),
                    )
                ]
            ],
        )


def test_unalignable_text_fails_with_safe_bounded_source_context() -> None:
    missing = "private-host-detail-" + ("x" * 300)

    with pytest.raises(MineruRuntimeError) as exc_info:
        normalize_mineru_output(
            markdown="unrelated Markdown",
            content_list=[
                [
                    _block(
                        "paragraph",
                        _spans("paragraph_content", _text(missing)),
                    )
                ]
            ],
        )

    message = str(exc_info.value)
    assert "content_list_version=v2" in message
    assert "page=0" in message
    assert "source_block=0" in message
    assert "native_label='paragraph'" in message
    assert "private-host-detail-" in message
    assert len(message) < 400
    assert missing not in message


def test_empty_simple_blocks_are_omitted_and_blank_pages_remain() -> None:
    payload = [
        [
            {"type": "title", "content": {"title_content": [], "level": []}},
            {
                "type": "paragraph",
                "content": {
                    "paragraph_content": [
                        {"type": "equation_inline", "content": ""},
                        {
                            "type": "hyperlink",
                            "content": "",
                            "url": "https://unused.test",
                        },
                    ]
                },
            },
            {
                "type": "list",
                "content": {
                    "list_type": [],
                    "list_items": [
                        {"item_type": "text", "item_content": [_text("   ")]}
                    ],
                },
            },
            {
                "type": "index",
                "content": {"list_type": [], "list_items": []},
            },
        ],
        [],
        [_block("paragraph", _spans("paragraph_content", _text("kept")))],
    ]

    result = normalize_mineru_output(
        markdown="kept",
        content_list=payload,
    )

    assert len(result.content.copy_blocks()) == 3
    assert result.content.copy_blocks()[:2] == [[], []]
    assert len(result.content.copy_blocks()[2]) == 1
    assert result.content.copy_blocks()[2][0]["index"] == 0
    assert result.content.copy_blocks()[2][0]["content"] == "kept"


@pytest.mark.parametrize(
    ("native_label", "content"),
    [
        ("code", {"code_content": [], "code_language": []}),
        ("algorithm", {"algorithm_content": []}),
        ("table", {"html": "   "}),
        ("image", {"content": ""}),
        ("chart", {"content": "\t"}),
    ],
)
def test_fully_empty_compound_blocks_do_not_require_geometry(
    native_label: str,
    content: dict[str, object],
) -> None:
    result = normalize_mineru_output(
        markdown="retained body",
        content_list=[
            [
                {"type": native_label, "content": content},
                _block(
                    "paragraph",
                    _spans("paragraph_content", _text("retained body")),
                ),
            ]
        ],
    )

    assert [block["native_label"] for block in result.content.copy_blocks()[0]] == [
        "paragraph"
    ]


@pytest.mark.parametrize(
    ("native_label", "content"),
    [
        (
            "code",
            {
                "code_caption": [{"type": "unknown_caption_span"}],
                "code_content": [],
                "code_footnote": "not-a-list",
                "code_language": [],
            },
        ),
        (
            "algorithm",
            {
                "algorithm_caption": [{"type": "unknown_caption_span"}],
                "algorithm_content": [],
                "algorithm_footnote": "not-a-list",
            },
        ),
        (
            "table",
            {
                "table_caption": [{"type": "unknown_caption_span"}],
                "html": "\t",
                "table_footnote": "not-a-list",
            },
        ),
        (
            "image",
            {
                "content": "",
                "image_caption": [{"type": "unknown_caption_span"}],
                "image_footnote": "not-a-list",
            },
        ),
        (
            "chart",
            {
                "content": "",
                "chart_caption": [{"type": "unknown_caption_span"}],
                "chart_footnote": "not-a-list",
            },
        ),
    ],
)
def test_empty_compound_bodies_ignore_caption_and_footnote_shapes_without_geometry(
    native_label: str,
    content: dict[str, object],
) -> None:
    markdown = "Caption and footnote text remains in Markdown\n\nretained body"
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                {"type": native_label, "content": content},
                _block(
                    "paragraph",
                    _spans("paragraph_content", _text("retained body")),
                ),
            ]
        ],
    )

    assert result.content.markdown == markdown
    assert [block["native_label"] for block in result.content.copy_blocks()[0]] == [
        "paragraph"
    ]


def test_blockless_visual_output_fails_canonical_mineru_admission() -> None:
    with pytest.raises(
        MineruRuntimeError,
        match="canonical OCR conversion failed.*at least one retained text block",
    ):
        normalize_mineru_output(
            markdown="![](images/temporary.png)\nFigure caption remains in Markdown\n",
            content_list=[
                [
                    _block(
                        "image",
                        {
                            "image_source": {"path": "images/temporary.png"},
                            "image_caption": [
                                _text("Figure caption remains in Markdown")
                            ],
                        },
                    )
                ]
            ],
        )


@pytest.mark.parametrize(
    ("native_label", "content", "markdown", "expected_label", "expected_native"),
    [
        (
            "table",
            {
                "html": "<table>body</table>",
                "table_caption": [_text("Caption")],
                "table_footnote": [{"type": "ignored_unknown_span"}],
            },
            "Caption\n\n<table>body</table>\n\nNote",
            "table",
            "table",
        ),
        (
            "code",
            {
                "code_caption": [_text("Caption")],
                "code_content": [_text("print(1)")],
                "code_language": "python",
                "code_footnote": [_text("Note")],
            },
            "Caption\n\n```python\nprint(1)\n```\n\nNote",
            "text",
            "code",
        ),
        (
            "algorithm",
            {
                "algorithm_caption": [_text("Caption")],
                "algorithm_content": [_text("step")],
                "algorithm_footnote": [_text("Note")],
            },
            'Caption\n\n<div class="mineru-algorithm" '
            'style="white-space: pre-wrap; font-family:monospace;">\n'
            "step\n</div>\n\nNote",
            "text",
            "algorithm",
        ),
        (
            "image",
            {
                "content": "recognized diagram text",
                "image_caption": [_text("Caption")],
                "image_footnote": [_text("Note")],
            },
            "Caption\n\nrecognized diagram text\n\nNote",
            "text",
            "image_content",
        ),
        (
            "chart",
            {
                "content": "<table><tr><td>chart data</td></tr></table>",
                "chart_caption": [_text("Caption")],
                "chart_footnote": [_text("Note")],
            },
            "Caption\n\n<table><tr><td>chart data</td></tr></table>\n\nNote",
            "table",
            "chart_content",
        ),
    ],
)
def test_compounds_emit_only_the_geometry_bearing_body(
    native_label: str,
    content: dict[str, object],
    markdown: str,
    expected_label: str,
    expected_native: str,
) -> None:
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[[_block(native_label, content)]],
    )

    assert result.content.markdown == markdown
    assert len(result.content.copy_blocks()[0]) == 1
    block = result.content.copy_blocks()[0][0]
    assert (block["index"], block["label"], block["native_label"]) == (
        0,
        expected_label,
        expected_native,
    )
    assert block["content"] == markdown.removeprefix("Caption\n\n").removesuffix(
        "\n\nNote"
    )


def test_retained_table_does_not_traverse_ordered_caption_or_footnote_spans() -> None:
    markdown = "repeat $x$ repeat\n\n<table>body</table>\n\nNote"
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=[
            [
                _block(
                    "table",
                    {
                        "table_caption": [
                            _text("repeat "),
                            {"type": "equation_inline", "content": "x"},
                            _text(" repeat"),
                        ],
                        "html": "<table>body</table>",
                        "table_footnote": [_text("Note")],
                    },
                    bbox=[13, 24, 150, 260],
                )
            ]
        ],
    )

    assert result.content.markdown == markdown
    assert result.content.copy_blocks()[0] == [
        {
            "index": 0,
            "label": "table",
            "native_label": "table",
            "bbox_2d": [13, 24, 150, 260],
            "polygon": [[13, 24], [150, 24], [150, 260], [13, 260]],
            "content": "<table>body</table>",
        }
    ]


def test_omitted_compounds_are_reindexed_around_retained_bodies() -> None:
    result = normalize_mineru_output(
        markdown="Caption\n\n<table>body</table>\n\nafter",
        content_list=[
            [
                _block("image", {"image_caption": [_text("Caption")]}),
                _block(
                    "table",
                    {"html": "<table>body</table>", "table_caption": []},
                ),
                _block("chart", {"content": ""}),
                _block("paragraph", _spans("paragraph_content", _text("after"))),
            ]
        ],
    )

    assert [
        (block["index"], block["native_label"], block["content"])
        for block in result.content.copy_blocks()[0]
    ] == [
        (0, "table", "<table>body</table>"),
        (1, "paragraph", "after"),
    ]


def test_missing_compound_body_fails_with_bounded_member_context() -> None:
    missing = "missing-table-body-" + "x" * 300
    with pytest.raises(MineruRuntimeError) as exc_info:
        normalize_mineru_output(
            markdown="unrelated Markdown",
            content_list=[
                [
                    _block(
                        "table",
                        {
                            "html": missing,
                            "table_caption": [{"type": "ignored_unknown_span"}],
                        },
                    )
                ]
            ],
        )

    message = str(exc_info.value)
    assert "page=0" in message
    assert "source_block=0" in message
    assert ".html" in message
    assert len(message) < 500
    assert missing not in message


def test_extra_provider_fields_and_unused_nested_values_are_ignored() -> None:
    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [
                {
                    **_block(
                        "paragraph",
                        {"paragraph_content": [_text("body")], "unused": []},
                    ),
                    "anchor": [],
                    "future": True,
                }
            ]
        ],
    )

    assert result.content.copy_blocks()[0][0]["content"] == "body"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "at least one page"),
        (([],), "must be a list"),
        ([[{"type": "paragraph"}]], "malformed shape"),
        ([[{"ty\x00pe": "paragraph"}]], "malformed shape"),
        ([[_block("para\x00graph", {})]], "unsupported value"),
        (
            [[_block("paragraph", {"paragraph_content": (_text("body"),)})]],
            "must be a list",
        ),
        (
            [
                [
                    {
                        **_block(
                            "paragraph",
                            _spans("paragraph_content", _text("body")),
                        ),
                        "bbox": [0, True, 10, 20],
                    }
                ]
            ],
            "four integer coordinates",
        ),
    ],
)
def test_v2_rejects_malformed_used_values(payload: object, message: str) -> None:
    with pytest.raises(MineruRuntimeError, match=message):
        normalize_mineru_output(
            markdown="body",
            content_list=payload,
        )
