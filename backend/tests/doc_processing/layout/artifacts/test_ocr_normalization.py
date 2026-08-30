from __future__ import annotations

import pytest

from app.ingestion.ocr_providers.contracts import OcrParseResult
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.ocr_normalization import (
    OCR_NORMALIZATION_REVISION,
    normalize_ocr_math_whitespace,
)
from doc_processing.selection.compact_page_ownership import (
    PageMarkdownRange,
    partition_markdown_across_ocr_pages,
)
from tests.ocr_fixtures import canonical_ocr_block


def test_math_whitespace_normalization_is_conservative_and_idempotent() -> None:
    source = (
        "Prose keeps ordinary spaces and x _ y. "
        r"$\mathbb { C } + x _ { 1 } + \mathrm { Hom } ( A , B )$ "
        r"and \(u ^ { 2 } + two words\). "
        r"`$z _ { 3 }$`"
    )
    expected = (
        "Prose keeps ordinary spaces and x _ y. "
        r"$\mathbb{C} + x_{1} + \mathrm{Hom} ( A , B )$ "
        r"and \(u^{2} + two words\). "
        r"`$z _ { 3 }$`"
    )

    normalized = normalize_ocr_math_whitespace(source)

    assert normalized == expected
    assert normalize_ocr_math_whitespace(normalized) == normalized
    assert OCR_NORMALIZATION_REVISION == 1


@pytest.mark.parametrize(
    "command",
    [
        r"\emph",
        r"\hbox",
        r"\mbox",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\textmd",
        r"\textnormal",
        r"\textrm",
        r"\textsf",
        r"\texttt",
        r"\textup",
    ],
)
def test_text_mode_arguments_preserve_their_whitespace(command: str) -> None:
    assert (
        normalize_ocr_math_whitespace(rf"${command} {{some stuff}}$")
        == rf"${command}{{some stuff}}$"
    )

    source = rf"$x _ {{ 1 }} + {command} {{  keep x _ y and {{ z ^ 2 }}  }}$"
    expected = rf"$x_{{1}} + {command}{{  keep x _ y and {{ z ^ 2 }}  }}$"

    normalized = normalize_ocr_math_whitespace(source)

    assert normalized == expected
    assert normalize_ocr_math_whitespace(normalized) == normalized


def test_text_mode_arguments_normalize_only_recognized_nested_syntax() -> None:
    source = (
        "$\\text { A  \\textbf { B } C and "
        "\\(x _ { 1 }\\) with \\foo { prose  spaces }  }$"
    )
    expected = (
        "$\\text{ A  \\textbf{ B } C and \\(x_{1}\\) with \\foo{ prose  spaces }  }$"
    )

    normalized = normalize_ocr_math_whitespace(source)

    assert normalized == expected
    assert normalize_ocr_math_whitespace(normalized) == normalized


@pytest.mark.parametrize(
    ("block_contents", "expected_contents"),
    [
        (("$x ", "_ { 1 }$"), ("$x", "_{1}$")),
        (("$x _", " { 1 }$"), ("$x_", "{1}$")),
        ((r"$\\mathbb ", "{ C }$"), (r"$\\mathbb", "{C}$")),
        (("$x_{ ", "1 }$"), ("$x_{", "1}$")),
    ],
)
def test_document_normalization_projects_math_edits_across_block_boundaries(
    block_contents: tuple[str, str],
    expected_contents: tuple[str, str],
) -> None:
    first = canonical_ocr_block(
        block_contents[0],
        index=3,
        bbox_2d=[10, 20, 30, 40],
    )
    second = canonical_ocr_block(
        block_contents[1],
        index=8,
        bbox_2d=[50, 60, 70, 80],
    )

    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(block_contents),
            blocks=[[first, second]],
        )
    )

    blocks = result.content.copy_blocks()[0]
    assert result.content.markdown == "".join(expected_contents)
    assert tuple(block["content"] for block in blocks) == expected_contents
    assert "".join(block["content"] for block in blocks) == result.content.markdown
    assert blocks[0]["bbox_2d"] == [10, 20, 30, 40]
    assert blocks[1]["bbox_2d"] == [50, 60, 70, 80]


def test_parse_admission_normalizes_markdown_and_blocks_without_geometry_changes() -> (
    None
):
    first = r"First page has $\mathbb { C }$ and ordinary words."
    second = r"\mathrm { Hom } ( A , B ) \text { in }"
    first_block = canonical_ocr_block(
        first,
        index=7,
        bbox_2d=[10, 20, 300, 80],
        polygon=[[10, 20], [300, 20], [300, 80], [10, 80]],
    )
    second_block = canonical_ocr_block(
        second,
        index=4,
        label="formula",
        native_label="equation_interline",
        bbox_2d=[40, 100, 500, 180],
        polygon=[[40, 100], [500, 100], [500, 180], [40, 180]],
    )

    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=f"{first}\n\n{second}",
            blocks=[[first_block], [second_block]],
        )
    )

    assert result.content.markdown == (
        r"First page has $\mathbb{C}$ and ordinary words."
        "\n\n"
        r"\mathrm{Hom} ( A , B ) \text{ in }"
    )
    blocks = result.content.copy_blocks()
    assert blocks[0][0]["content"] == (
        r"First page has $\mathbb{C}$ and ordinary words."
    )
    assert blocks[1][0]["content"] == r"\mathrm{Hom} ( A , B ) \text{ in }"
    assert blocks[0][0]["bbox_2d"] == [10, 20, 300, 80]
    assert blocks[1][0]["polygon"] == [
        [40, 100],
        [500, 100],
        [500, 180],
        [40, 180],
    ]
    second_start = result.content.markdown.index(r"\mathrm{Hom}")
    assert partition_markdown_across_ocr_pages(
        result.content.markdown,
        blocks,
    ) == (
        PageMarkdownRange(0, second_start),
        PageMarkdownRange(second_start, len(result.content.markdown)),
    )
