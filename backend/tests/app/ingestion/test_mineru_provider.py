from __future__ import annotations

import builtins
from copy import deepcopy
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.ocr_providers.contracts import OcrProviderUnavailableError
import app.ingestion.ocr_providers.mineru as mineru_module
from app.ingestion.ocr_providers.mineru import (
    MineruProvider,
    UnavailableMineruProvider,
    normalize_mineru_output,
)
import app.ingestion.ocr_providers.mineru_runtime as runtime_module
import doc_processing.layout.bbox_index as bbox_index_module
import doc_processing.layout.ocr_content as ocr_content_module
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutionContext,
    MineruInvocationSettings,
    MineruRawOutput,
    MineruRawRunner,
    MineruRuntimeError,
    UnavailableMineruRuntime,
    capture_process_mineru_readiness,
)
from app.settings.ocr import (
    GlmOcrPreference,
    get_process_boot_ocr_preference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    serialize_ocr_boot_preference,
)
from doc_processing.matching.text_spans import find_strict_full_text_span
from tests.app.observability.persistence_fakes import BrokenSessionFactory
from tests.app.observability.logging_helpers import capture_app_logger


FIXTURE_ROOT = Path(__file__).parents[2] / "fixtures" / "mineru"


def _invocation() -> MineruInvocationSettings:
    return MineruInvocationSettings()


def _spans(field: str, *spans: dict[str, object]) -> dict[str, object]:
    return {field: list(spans)}


def _text(content: str) -> dict[str, object]:
    return {"type": "text", "content": content}


def _block(
    native_label: str,
    content: object,
    *,
    bbox: list[int] | None = None,
) -> dict[str, object]:
    return {
        "type": native_label,
        "content": content,
        "bbox": bbox or [10, 20, 300, 60],
    }


def _paired_semantics_fixture() -> tuple[str, object]:
    markdown = (
        "# Title\n\n"
        "left $x_y$ and [source](https://example.test)\n\n"
        "\\- first\\_name\\*  \nsecond\n\n"
        "reference one\n\nreference two\n\n"
        "$$\nz = 1\n$$\n\n"
        "Table caption\n\n<table><tr><td>A</td></tr></table>\n\n"
        "Code caption\n\n```python\nspecial_op = 1\n```\n\nCode note\n\n"
        '<div class="mineru-algorithm" '
        'style="white-space: pre-wrap; font-family:monospace;">\n'
        "step $n_1 &gt; 0$\n</div>\n\n"
        "![](images/image.png)  \nImage caption\n\n"
        "![](./images/chart.png)\nChart  \ncaption\n"
    )
    payload = [
        [
            _block(
                "title",
                {"title_content": [_text("Title")], "level": 1},
                bbox=[11, 21, 301, 61],
            ),
            _block(
                "paragraph",
                _spans(
                    "paragraph_content",
                    _text("left "),
                    {"type": "equation_inline", "content": "x_y"},
                    _text(" and "),
                    {
                        "type": "hyperlink",
                        "content": "source",
                        "url": "https://example.test",
                        "children": [_text("source")],
                    },
                ),
            ),
            _block(
                "list",
                {
                    "list_type": "text_list",
                    "list_items": [
                        {
                            "item_type": "text",
                            "item_content": [_text("- first_name*")],
                        },
                        {"item_type": "text", "item_content": [_text("second")]},
                    ],
                },
            ),
            _block(
                "index",
                {
                    "list_type": "reference_list",
                    "list_items": [
                        {
                            "item_type": "text",
                            "item_content": [_text("reference one")],
                        },
                        {
                            "item_type": "text",
                            "item_content": [_text("reference two")],
                        },
                    ],
                },
            ),
            _block(
                "equation_interline",
                {"math_content": "z = 1", "math_type": "latex"},
            ),
            _block(
                "table",
                {
                    "html": "<table><tr><td>A</td></tr></table>",
                    "table_caption": [_text("Table caption")],
                },
            ),
            _block(
                "code",
                {
                    "code_caption": [_text("Code caption")],
                    "code_content": [_text("special_op = 1")],
                    "code_language": "python",
                    "code_footnote": [_text("Code note")],
                },
            ),
            _block(
                "algorithm",
                {
                    "algorithm_content": [
                        _text("step "),
                        {"type": "equation_inline", "content": "n_1 > 0"},
                    ]
                },
            ),
            _block(
                "image",
                {
                    "image_source": {"path": "images/image.png"},
                    "image_caption": [_text("Image caption")],
                },
            ),
            _block(
                "chart",
                {
                    "image_source": {"path": "images/chart.png"},
                    "chart_caption": [_text("Chart"), _text("caption")],
                },
            ),
        ],
        [],
    ]
    return markdown, payload


def test_v2_maps_paired_markdown_semantics_and_preserves_canonical_shape() -> None:
    markdown, payload = _paired_semantics_fixture()

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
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

    cursor = 0
    for page in result.content.copy_blocks():
        for block in page:
            content = block["content"]
            if content is None:
                continue
            span = find_strict_full_text_span(
                result.content.markdown, content, start_at=cursor
            )
            assert span is not None
            cursor = span[1]


def test_canonical_conversion_does_not_reparse_trusted_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_external_parse(payload: object) -> None:
        del payload
        pytest.fail("MinerU canonical blocks must not re-enter the external parser")

    monkeypatch.setattr(
        bbox_index_module,
        "parse_external_ocr_blocks_payload",
        unexpected_external_parse,
    )
    monkeypatch.setattr(
        ocr_content_module,
        "parse_external_ocr_blocks_payload",
        unexpected_external_parse,
    )
    monkeypatch.setattr(
        mineru_module,
        "parse_external_ocr_blocks_payload",
        unexpected_external_parse,
        raising=False,
    )

    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [_block("paragraph", _spans("paragraph_content", _text("body")))]
        ],
        invocation=_invocation(),
    )

    assert result.content.copy_blocks()[0][0]["content"] == "body"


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
        invocation=_invocation(),
    )

    assert "\x00" not in result.content.markdown
    assert "![](images/temp.png)" not in result.content.markdown
    assert "[kept](images/not-image-only.png)\r\n" in result.content.markdown
    assert "![](https://example.test/image.png)\r\n" in result.content.markdown
    assert "inline ![](images/inline.png) stays\r\n" in result.content.markdown
    assert result.content.copy_blocks()[0][0]["content"] == "before"
    assert raw_text_span["content"] == "before\x00"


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
        invocation=_invocation(),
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
        invocation=_invocation(),
    )

    assert result.content.copy_blocks()[0][0]["content"] == "body"
    assert ignored["opaque"] == "ignored\x00value"


def test_mineru_ownership_transfer_avoids_canonical_pages_deepcopy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transferred: list[object] = []
    owned_factory = ocr_content_module.CanonicalOcrContent.from_owned_admitted.__func__

    def record_owned_factory(cls, *, markdown: str, blocks):
        transferred.append(blocks)
        return owned_factory(cls, markdown=markdown, blocks=blocks)

    def unexpected_deepcopy(payload: object):
        raise AssertionError(f"fresh MinerU blocks were deep-copied: {payload!r}")

    monkeypatch.setattr(
        ocr_content_module.CanonicalOcrContent,
        "from_owned_admitted",
        classmethod(record_owned_factory),
    )
    monkeypatch.setattr(ocr_content_module, "deepcopy", unexpected_deepcopy)

    result = normalize_mineru_output(
        markdown="body",
        content_list=[
            [_block("paragraph", _spans("paragraph_content", _text("body")))]
        ],
        invocation=_invocation(),
    )

    assert len(transferred) == 1
    assert result.content.borrow_blocks() is transferred[0]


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
        invocation=_invocation(),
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
            invocation=_invocation(),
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
            invocation=_invocation(),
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
            invocation=_invocation(),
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
            invocation=_invocation(),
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
        invocation=_invocation(),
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
        invocation=_invocation(),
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
        invocation=_invocation(),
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
            invocation=_invocation(),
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
        invocation=_invocation(),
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
        invocation=_invocation(),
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
        invocation=_invocation(),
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
            invocation=_invocation(),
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
        invocation=_invocation(),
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
            invocation=_invocation(),
        )


class _RawOutputRunner:
    execution_context = MineruExecutionContext(
        runtime=AvailableMineruRuntime(
            executable="/opt/mineru",
            version="3.4.0",
            discovery_source="configured",
        ),
        invocation=MineruInvocationSettings(),
    )

    def __init__(self, *, content_list: object) -> None:
        self.content_list = content_list

    async def run_pdf(self, source_pdf: bytes) -> MineruRawOutput:
        assert source_pdf == b"pdf"
        return MineruRawOutput(
            markdown="line one",
            content_list=self.content_list,
        )


def test_provider_retains_identity_semantics_and_hides_runner_context() -> None:
    runner = _RawOutputRunner(content_list=[])
    provider = MineruProvider(runner)
    equivalent_provider = MineruProvider(runner)

    assert provider is not equivalent_provider
    assert provider != equivalent_provider
    assert len({provider, equivalent_provider}) == 2
    assert hash(provider) == object.__hash__(provider)
    representation = repr(provider)
    context = runner.execution_context
    for hidden_value in (
        context.runtime.executable,
        context.runtime.version,
        context.invocation.method,
        context.invocation.backend,
        context.invocation.effort,
    ):
        assert hidden_value not in representation
    assert repr(runner) not in representation
    assert not hasattr(provider, "execution_context")
    assert not hasattr(provider, "runner")
    assert not hasattr(provider, "readiness")
    assert not hasattr(provider, "invocation")


async def test_unavailable_provider_defers_stable_failure_to_readiness_boundary() -> (
    None
):
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )
    provider = UnavailableMineruProvider(readiness)

    assert provider.identity.observability_fields() == {"ocr_provider": "mineru"}
    assert provider.runtime_observability_payload(verify_generation=True) == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": True,
    }
    with pytest.raises(
        OcrProviderUnavailableError,
        match="MinerU executable was not found on PATH",
    ):
        await provider.ensure_ready()


def _capture_service_stage_records(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    records: list[object] = []

    class _ObservabilityService:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        async def record_event_record(self, record: object) -> None:
            records.append(record)

    monkeypatch.setattr(
        "app.observability.stage_recorder.ObservabilityService",
        _ObservabilityService,
    )
    return records


async def test_unavailable_provider_fails_through_service_runtime_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )
    provider = UnavailableMineruProvider(readiness)
    service = DocumentOcrService(
        BrokenSessionFactory(),
        settings=Settings(_env_file=None),
        provider=provider,
    )
    records = _capture_service_stage_records(monkeypatch)
    recorder = service._stage_recorder(uuid4(), None)

    with pytest.raises(OcrProviderUnavailableError) as exc_info:
        await service._ensure_runtime_observed(recorder)

    assert str(exc_info.value) == (
        "MinerU OCR execution is unavailable: MinerU executable was not found on PATH."
    )
    assert [record.event_type for record in records] == [
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.failed",
    ]
    assert records[0].payload_json == {
        "stage": "runtime_ensure",
        "status": "started",
        "ocr_provider": "mineru",
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": False,
    }
    assert records[1].payload_json == {
        "stage": "runtime_ensure",
        "status": "failed",
        "ocr_provider": "mineru",
    }
    assert records[1].error_type == "OcrProviderUnavailableError"


async def test_ready_provider_reaches_parse_through_service_runtime_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _RawOutputRunner(
        content_list=[
            [_block("paragraph", _spans("paragraph_content", _text("line one")))]
        ],
    )
    provider = MineruProvider(runner)
    service = DocumentOcrService(
        BrokenSessionFactory(),
        settings=Settings(_env_file=None),
        provider=provider,
    )
    records = _capture_service_stage_records(monkeypatch)
    recorder = service._stage_recorder(uuid4(), None)

    await service._ensure_runtime_observed(recorder)
    result = await service._parse_document_observed(b"pdf", recorder)

    assert result.content.markdown == "line one"
    assert [record.event_type for record in records] == [
        "document_pipeline.ocr.runtime_ensure.started",
        "document_pipeline.ocr.runtime_ensure.ready",
        "document_pipeline.ocr.parse.started",
        "document_pipeline.ocr.parse.succeeded",
    ]
    assert all(record.payload_json["ocr_provider"] == "mineru" for record in records)
    assert all(
        record.payload_json["ocr_provider_version"] == "3.4.0" for record in records
    )
    runtime_payload = {
        "ocr_provider": "mineru",
        "ocr_provider_version": "3.4.0",
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "verify_generation": False,
    }
    assert records[0].payload_json == {
        "stage": "runtime_ensure",
        "status": "started",
        **runtime_payload,
    }
    assert records[1].payload_json == {
        "stage": "runtime_ensure",
        "status": "ready",
        **runtime_payload,
    }


class _OwnedTemporaryDirectory:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __enter__(self) -> str:
        self.root.mkdir()
        return str(self.root)

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        shutil.rmtree(self.root)


async def test_runner_returns_data_before_temporary_outputs_are_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_root = tmp_path / "provider-owned-job"
    selected_paths: tuple[Path, Path] | None = None
    commands: list[tuple[str, ...]] = []
    real_normalize = mineru_module.normalize_mineru_output

    monkeypatch.setattr(
        runtime_module,
        "TemporaryDirectory",
        lambda **kwargs: _OwnedTemporaryDirectory(job_root),
    )

    async def fake_run(argv: tuple[str, ...], **kwargs):
        nonlocal selected_paths
        del kwargs
        commands.append(argv)
        output_root = Path(argv[argv.index("-o") + 1])
        nested = output_root / "source" / "auto"
        nested.mkdir(parents=True)
        markdown_path = nested / "source.md"
        content_list_path = nested / "source_content_list_v2.json"
        markdown_path.write_text("line one", encoding="utf-8")
        content_list_path.write_text(
            json.dumps(
                [
                    [
                        _block(
                            "paragraph",
                            _spans("paragraph_content", _text("line one")),
                        )
                    ]
                ]
            ),
            encoding="utf-8",
        )
        selected_paths = (markdown_path, content_list_path)
        return runtime_module._CommandResult(0, "")

    def checked_normalize(**kwargs):
        assert selected_paths is not None
        assert not job_root.exists()
        assert all(not path.exists() for path in selected_paths)
        return real_normalize(**kwargs)

    monkeypatch.setattr(runtime_module, "_run_process", fake_run)
    monkeypatch.setattr(mineru_module, "normalize_mineru_output", checked_normalize)
    readiness = AvailableMineruRuntime(
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
    )

    context = MineruExecutionContext(runtime=readiness)
    runner = MineruRawRunner(context, settings=Settings(_env_file=None))
    provider = MineruProvider(runner)

    with capture_app_logger(caplog, 20, runtime_module.__name__):
        result = await provider.parse_pdf(b"pdf")

    assert result.content.markdown == "line one"
    assert runner.execution_context is context
    assert not hasattr(provider, "execution_context")
    assert not hasattr(provider, "runner")
    assert not hasattr(provider, "readiness")
    assert not hasattr(provider, "invocation")
    assert provider.identity.version == context.runtime.version
    assert provider.runtime_observability_payload(verify_generation=True) == {
        **context.invocation.observability_fields(),
        "verify_generation": True,
    }
    assert result.provider_metadata.observability_fields() == {
        **context.invocation.observability_fields(),
        "ocr_content_list_version": "v2",
    }
    assert commands[0][0] == context.runtime.executable
    assert commands[0][commands[0].index("-m") + 1] == context.invocation.method
    assert commands[0][commands[0].index("-b") + 1] == context.invocation.backend
    assert commands[0][commands[0].index("--effort") + 1] == context.invocation.effort
    execution_records = [
        record
        for record in caplog.records
        if record.name == runtime_module.__name__
        and record.message.startswith("MinerU execution")
    ]
    assert len(execution_records) == 2
    assert all(
        record.ocr_provider_version == context.runtime.version
        and record.ocr_method == context.invocation.method
        and record.ocr_backend == context.invocation.backend
        and record.ocr_effort == context.invocation.effort
        for record in execution_records
    )
    assert selected_paths is not None
    assert not job_root.exists()
    assert all(not path.exists() for path in selected_paths)


async def test_provider_normalizes_runner_output_and_carries_metadata() -> None:
    runner = _RawOutputRunner(
        content_list=(
            [
                [
                    _block(
                        "paragraph",
                        _spans("paragraph_content", _text("line one")),
                    )
                ]
            ]
        ),
    )
    provider = MineruProvider(runner)

    result = await provider.parse_pdf(b"pdf")

    assert provider.identity.observability_fields() == {
        "ocr_provider": "mineru",
        "ocr_provider_version": "3.4.0",
    }
    assert result.provider_metadata.observability_fields() == {
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }
    assert result.summary_payload() == {
        "markdown_char_count": 8,
        "page_count": 1,
        "block_count": 1,
        "ocr_method": "auto",
        "ocr_backend": "hybrid-engine",
        "ocr_effort": "medium",
        "ocr_content_list_version": "v2",
    }


@pytest.mark.parametrize(
    ("fixture_name", "expected_pages", "expected_native_labels"),
    [
        (
            "hybrid_text",
            18,
            {
                "title",
                "paragraph",
                "equation_interline",
                "list",
                "table",
            },
        ),
        (
            "scanned_ocr",
            44,
            {
                "paragraph",
                "code",
                "algorithm",
            },
        ),
        ("documented_hyperlink", 1, {"paragraph"}),
        (
            "scanned_html_before_caption",
            1,
            {"table"},
        ),
        (
            "page_policy",
            7,
            {"paragraph", "table"},
        ),
    ],
)
def test_compact_real_mineru_v2_fixture_is_admitted(
    fixture_name: str,
    expected_pages: int,
    expected_native_labels: set[str],
) -> None:
    markdown = (FIXTURE_ROOT / f"{fixture_name}.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / f"{fixture_name}_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )

    assert len(result.content.copy_blocks()) == expected_pages
    assert expected_native_labels <= {
        block["native_label"] for page in result.content.copy_blocks() for block in page
    }
    cursor = 0
    for page in result.content.copy_blocks():
        for block in page:
            content = block["content"]
            if content is not None:
                span = find_strict_full_text_span(
                    result.content.markdown,
                    content,
                    start_at=cursor,
                )
                assert span is not None
                cursor = span[1]


def test_real_hybrid_fixture_preserves_exact_markdown_blocks_and_geometry() -> None:
    markdown = (FIXTURE_ROOT / "hybrid_text.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "hybrid_text_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )
    image_line = "![](images/7a0712fa5e06e4b5eeb0dc94070ca6943256a73fe20284f4c2bc14c366c306f3.jpg)  \n"
    equation = (
        "$$\n"
        "\\hat {A} _ {i} = \\frac {r (x , y _ {i}) - \\mathrm{mean} "
        "(\\{r (x , y _ {j}) \\} _ {j = 1} ^ {G})}{\\mathrm{std} "
        "(\\{r (x , y _ {j}) \\} _ {j = 1} ^ {G})}\\tag{1}\n"
        "$$"
    )
    reference = (
        "Lang Feng, Zhenghai Xue, Tingcong Liu, and Bo An. Group-in-group "
        "policy optimization for llm agent training, 2025. URL "
        "https://arxiv.org/abs/2012.40084."
    )
    caption = "Table 9: Training hyperparameters for Qwen2.5-Math-1.5B (Dr. GRPO)."
    table = (
        "<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>RL "
        "Algorithm</td><td>Dr. GRPO</td></tr><tr><td>Learning Rate</td><td> "
        "$5 \\times 10^{-6}$ </td></tr><tr><td>Train Batch "
        "Size</td><td>128</td></tr><tr><td>Group Size "
        "(G)</td><td>8</td></tr><tr><td>Max Response "
        "Length</td><td>3072</td></tr><tr><td>KL "
        "Coefficient</td><td>0</td></tr><tr><td>Clip Range "
        "(ε)</td><td>0.2</td></tr><tr><td>Epochs</td><td>8</td></tr></table>"
    )

    assert result.content.markdown == markdown.replace(image_line, "\n")
    assert image_line.strip() not in result.content.markdown
    assert caption in result.content.markdown
    assert result.content.copy_blocks()[1] == []
    assert result.content.copy_blocks()[13] == []
    assert result.content.copy_blocks()[15] == []
    assert [
        (
            page_index,
            block["index"],
            block["label"],
            block["native_label"],
            block["bbox_2d"],
            block["polygon"],
            block["content"],
        )
        for page_index, page in enumerate(result.content.copy_blocks())
        for block in page
    ] == [
        (
            0,
            0,
            "text",
            "title",
            [119, 119, 875, 169],
            [[119, 119], [875, 119], [875, 169], [119, 169]],
            "# IS ONE LAYER ENOUGH? TRAINING A SINGLE TRANSFORMERLAYER CAN MATCH "
            "FULL-PARAMETER RL TRAINING",
        ),
        (
            2,
            0,
            "text",
            "paragraph",
            [112, 415, 380, 430],
            [[112, 415], [380, 415], [380, 430], [112, 430]],
            "In summary, our main contributions are:",
        ),
        (
            2,
            1,
            "formula",
            "equation_interline",
            [369, 773, 627, 810],
            [[369, 773], [627, 773], [627, 810], [369, 810]],
            equation,
        ),
        (
            14,
            0,
            "text",
            "list",
            [114, 678, 883, 705],
            [[114, 678], [883, 678], [883, 705], [114, 705]],
            reference,
        ),
        (
            17,
            0,
            "table",
            "table",
            [372, 330, 625, 470],
            [[372, 330], [625, 330], [625, 470], [372, 470]],
            table,
        ),
    ]


def test_real_ocr_fixture_omits_visual_markers_and_keeps_markdown_captions() -> None:
    markdown = (FIXTURE_ROOT / "scanned_ocr.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "scanned_ocr_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )
    chart_line = "![](images/cecfc47877c43d5ee72eaba49cdcddcabde4e571846c1f4de1e69c348fd1f263.jpg)  \n"
    image_line = "![](images/e55d7f837da9bf95bc9c1bb8fe93dd67bbaf3f07499265ee659a0982cb441357.jpg)  \n"

    assert result.content.markdown == markdown.replace(chart_line, "\n").replace(
        image_line, "\n"
    )
    assert "images/" not in result.content.markdown
    assert result.content.copy_blocks()[0] == []
    assert result.content.copy_blocks()[42] == []
    assert result.content.copy_blocks()[43] == []
    assert "(a) k==q-1" in result.content.markdown
    assert "Figure 15. Heatmaps supporting the program" in result.content.markdown
    assert [
        (
            page_index,
            block["index"],
            block["label"],
            block["native_label"],
            block["bbox_2d"],
            block["polygon"],
            block["content"],
        )
        for page_index, page in enumerate(result.content.copy_blocks())
        for block in page
        if page_index in {5, 43}
    ] == [
        (
            5,
            0,
            "text",
            "code",
            [107, 133, 468, 285],
            [[107, 133], [468, 133], [468, 285], [107, 285]],
            "```python\n"
            "s1 = select(q=pos, k=pos, op=(k==q-1)\n"
            "a1 = aggregate(s=s1, v=token)\n"
            "s2 = select(q=token, k=a1, op=(k==q),\n"
            "        special_op=(k==BOS))\n"
            "a2 = aggregate(s=s2, v=token)\n"
            "logits1 = project(inp=a2,\n"
            "            op=(inp==out),\n"
            "            special_op=(uniform selection))\n"
            "logits2 = project(op=\n"
            "7. prediction = softmax(logits1+\n"
            "        logits2)\n"
            "```",
        ),
    ]


def test_real_ocr_table_fixture_retains_only_the_html_body_geometry() -> None:
    markdown = (FIXTURE_ROOT / "scanned_html_before_caption.md").read_text(
        encoding="utf-8"
    )
    payload = json.loads(
        (FIXTURE_ROOT / "scanned_html_before_caption_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )

    assert [
        (block["index"], block["label"], block["native_label"])
        for block in result.content.copy_blocks()[0]
    ] == [(0, "table", "table")]
    assert result.content.copy_blocks()[0][0]["content"].startswith("<table>")
    assert result.content.copy_blocks()[0][0]["bbox_2d"] == [86, 74, 893, 566]
    assert "Discovering Interpretable Algorithms by Decompiling Transformers" in (
        result.content.markdown
    )
    assert "Table 4. Our library of primitives for A, b." in result.content.markdown


def test_real_page_policy_fixture_preserves_pages_and_conservative_geometry() -> None:
    markdown = (FIXTURE_ROOT / "page_policy.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "page_policy_content_list_v2.json").read_text(encoding="utf-8")
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )

    assert len(result.content.copy_blocks()) == 7
    assert [len(page) for page in result.content.copy_blocks()] == [1, 0, 0, 0, 0, 0, 1]
    assert result.content.copy_blocks()[0][0]["native_label"] == "paragraph"
    assert result.content.copy_blocks()[0][0]["bbox_2d"] == [178, 80, 818, 101]
    assert result.content.copy_blocks()[6][0]["native_label"] == "table"
    assert result.content.copy_blocks()[6][0]["bbox_2d"] == [166, 360, 433, 422]
    assert all(
        block["native_label"] not in {"page_number", "page_footnote", "page_aside_text"}
        for page in result.content.copy_blocks()
        for block in page
    )
    assert "Figure 2: Verdict composition" in result.content.markdown
    assert "Table 5: Statement-only autoformalization" in result.content.markdown
    assert [
        block["content"] for page in result.content.copy_blocks() for block in page
    ] == [
        "TheoremGraph: Bridging Formal and Informal Mathematics",
        "<table><tr><td>Cond.</td><td>TC</td><td>Strict</td><td>Eval.</td>"
        "<td>Tok.</td><td>Calls</td></tr><tr><td>None</td><td>22/24</td>"
        "<td>4/24</td><td>5/24</td><td>52k</td><td>276</td></tr>"
        "<tr><td>RAG</td><td>20/24</td><td>6/24</td><td>8/24</td>"
        "<td>14k</td><td>68</td></tr><tr><td>Library</td><td>23/24</td>"
        "<td>5/24</td><td>6/24</td><td>52k</td><td>275</td></tr>"
        "<tr><td>RAG+Library</td><td>24/24</td><td>7/24</td><td>8/24</td>"
        "<td>37k</td><td>188</td></tr></table>",
    ]


def test_documented_hyperlink_pair_preserves_exact_markdown_spelling() -> None:
    markdown = (FIXTURE_ROOT / "documented_hyperlink.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "documented_hyperlink_content_list_v2.json").read_text(
            encoding="utf-8"
        )
    )

    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )

    assert (
        result.content.markdown
        == "See [MinerU](https://github.com/opendatalab/MinerU).\n"
    )
    assert result.content.copy_blocks() == [
        [
            {
                "index": 0,
                "label": "text",
                "native_label": "paragraph",
                "bbox_2d": [100, 200, 700, 240],
                "polygon": [
                    [100, 200],
                    [700, 200],
                    [700, 240],
                    [100, 240],
                ],
                "content": "See [MinerU](https://github.com/opendatalab/MinerU).",
            }
        ]
    ]


@pytest.mark.parametrize(
    ("preference", "readiness"),
    [
        (
            MineruOcrPreference(
                provider="mineru",
                mineru_executable="/opt/mineru",
            ),
            AvailableMineruRuntime(
                executable="/opt/mineru",
                version="3.4.0",
                discovery_source="configured",
            ),
        ),
        (
            MineruOcrPreference(provider="mineru", mineru_executable=None),
            AvailableMineruRuntime(
                executable="/usr/local/bin/mineru",
                version="3.4.0",
                discovery_source="path",
            ),
        ),
    ],
    ids=("configured", "path"),
)
async def test_ready_mineru_composition_does_not_import_glm(
    monkeypatch: pytest.MonkeyPatch,
    preference: MineruOcrPreference,
    readiness: AvailableMineruRuntime,
) -> None:
    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    await capture_process_mineru_readiness(preference, resolver=_Resolver())
    real_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name == "app.ingestion.ocr_providers.glm":
            pytest.fail("MinerU composition imported the GLM provider")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(provider, MineruProvider)
    assert provider.identity.version == readiness.version


async def test_repeated_mineru_composition_reuses_worker_snapshot_without_reprobe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru",
    )
    readiness = AvailableMineruRuntime(
        executable="/opt/mineru",
        version="3.4.0",
        discovery_source="configured",
    )

    class _Resolver:
        calls = 0

        async def resolve(self, selected_preference):
            self.calls += 1
            assert selected_preference == preference
            return readiness

    resolver = _Resolver()
    await capture_process_mineru_readiness(preference, resolver=resolver)
    captured_contexts: list[MineruExecutionContext] = []
    real_runner = MineruRawRunner

    def capturing_runner(
        context: MineruExecutionContext,
        *,
        settings: Settings,
    ) -> MineruRawRunner:
        captured_contexts.append(context)
        return real_runner(context, settings=settings)

    monkeypatch.setattr(runtime_module, "MineruRawRunner", capturing_runner)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        first = build_boot_ocr_provider(Settings(_env_file=None))
        second = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(first, MineruProvider)
    assert isinstance(second, MineruProvider)
    assert len(captured_contexts) == 2
    assert all(context.runtime is readiness for context in captured_contexts)
    assert all(
        context.invocation == MineruInvocationSettings()
        for context in captured_contexts
    )
    assert resolver.calls == 1


def test_mineru_composition_requires_captured_worker_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        with pytest.raises(RuntimeError, match="has not been captured"):
            build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()


async def test_mineru_composition_rejects_glm_worker_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await capture_process_mineru_readiness(GlmOcrPreference(provider="glmocr"))
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        with pytest.raises(RuntimeError, match="no captured MinerU runtime"):
            build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()


async def test_mineru_composition_builds_captured_unavailable_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preference = MineruOcrPreference(provider="mineru", mineru_executable=None)
    readiness = UnavailableMineruRuntime(
        reason="MinerU executable was not found on PATH.",
        discovery_source="path",
    )

    class _Resolver:
        async def resolve(self, selected_preference):
            assert selected_preference == preference
            return readiness

    await capture_process_mineru_readiness(preference, resolver=_Resolver())
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(preference),
    )
    get_process_boot_ocr_preference.cache_clear()

    try:
        provider = build_boot_ocr_provider(Settings(_env_file=None))
    finally:
        get_process_boot_ocr_preference.cache_clear()

    assert isinstance(provider, UnavailableMineruProvider)
    assert provider.readiness is readiness
