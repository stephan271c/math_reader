from __future__ import annotations

import json

import pytest

from app.ingestion.ocr_providers.mineru import normalize_mineru_output
from doc_processing.matching.text_spans import find_strict_full_text_span
from tests.app.ingestion.mineru_provider_scenarios import (
    FIXTURE_ROOT,
    _invocation,
)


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
def test_compact_synthetic_mineru_v2_fixture_is_admitted(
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


def test_synthetic_hybrid_fixture_preserves_exact_markdown_blocks_and_geometry() -> (
    None
):
    markdown = (FIXTURE_ROOT / "hybrid_text.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "hybrid_text_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )
    image_line = "![](images/synthetic-hybrid-table.jpg)\n"
    equation = (
        "$$\n"
        "s_i = \\frac{x_i - \\operatorname{mean}(x)}"
        "{1 + \\operatorname{spread}(x)}\\tag{1}\n"
        "$$"
    )
    reference = (
        "A. Example and B. Fixture. Synthetic parsing patterns for sparse pages, 2042."
    )
    caption = "Table 4: Synthetic parser settings."
    table = (
        "<table><tr><td>Setting</td><td>Value</td></tr>"
        "<tr><td>Mode</td><td>Hybrid</td></tr>"
        "<tr><td>Span Budget</td><td>128</td></tr>"
        "<tr><td>Empty Pages</td><td>Preserved</td></tr></table>"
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
            "# SYNTHETIC SPARSE-PAGE EXTRACTION ATLAS",
        ),
        (
            2,
            0,
            "text",
            "paragraph",
            [112, 415, 380, 430],
            [[112, 415], [380, 415], [380, 430], [112, 430]],
            "This invented page summarizes the fixture's parsing cases:",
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


def test_synthetic_ocr_fixture_omits_visual_markers_and_keeps_captions() -> None:
    markdown = (FIXTURE_ROOT / "scanned_ocr.md").read_text(encoding="utf-8")
    payload = json.loads(
        (FIXTURE_ROOT / "scanned_ocr_content_list_v2.json").read_text(encoding="utf-8")
    )
    result = normalize_mineru_output(
        markdown=markdown,
        content_list=payload,
        invocation=_invocation(),
    )
    chart_line = "![](images/synthetic-ocr-chart.jpg)\n"
    image_line = "![](images/synthetic-ocr-heatmap.jpg)\n"

    assert result.content.markdown == markdown.replace(chart_line, "\n").replace(
        image_line, "\n"
    )
    assert "images/" not in result.content.markdown
    assert result.content.copy_blocks()[0] == []
    assert result.content.copy_blocks()[42] == []
    assert result.content.copy_blocks()[43] == []
    assert "(a) synthetic offset - 1" in result.content.markdown
    assert "Figure 15. Synthetic heatmap markers" in result.content.markdown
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
            'tokens = ["amber", "violet"]\n'
            "for token in tokens\n"
            "    score += lookup(token\n"
            "print(score))\n"
            "```",
        ),
    ]


def test_synthetic_ocr_table_fixture_retains_only_html_body_geometry() -> None:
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
    assert "Synthetic Matrix Token Workshop" in result.content.markdown
    assert "Table 4. Invented matrix tokens" in result.content.markdown


def test_synthetic_page_policy_preserves_pages_and_conservative_geometry() -> None:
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
    assert "Figure 2: Invented verdict counts" in result.content.markdown
    assert "Table 5: Synthetic routing outcomes" in result.content.markdown
    assert [
        block["content"] for page in result.content.copy_blocks() for block in page
    ] == [
        "Synthetic Reference Routing Report",
        "<table><tr><td>Mode</td><td>Exact</td><td>Review</td>"
        "<td>Calls</td></tr><tr><td>None</td><td>2/8</td><td>3/8</td>"
        "<td>12</td></tr><tr><td>Index</td><td>5/8</td><td>6/8</td>"
        "<td>9</td></tr><tr><td>Atlas</td><td>7/8</td><td>8/8</td>"
        "<td>6</td></tr></table>",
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
