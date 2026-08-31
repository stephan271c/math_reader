from __future__ import annotations

import pytest

import doc_processing.layout.artifacts.ocr_normalization as normalization_module
from app.ingestion.ocr_providers.contracts import OcrParseResult
from doc_processing.layout.artifacts.ocr_blocks import OcrTextBlockLabel
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.ocr_normalization import (
    OCR_NORMALIZATION_REVISION,
    normalize_canonical_ocr_content,
    normalize_canonical_ocr_content_with_projection,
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


@pytest.mark.parametrize(
    ("block_contents", "expected_contents"),
    [
        (("$x _ ", "{ 1 }", "$"), ("$x_", "{1}", "$")),
        (("$$x _ ", "{ 1 }", "$$"), ("$$x_", "{1}", "$$")),
        ((r"\(x _ ", "{ 1 }", r"\)"), (r"\(x_", "{1}", r"\)")),
        ((r"\[x _ ", "{ 1 }", r"\]"), (r"\[x_", "{1}", r"\]")),
        (("$x ", "_ { 1 }", "$"), ("$x", "_{1}", "$")),
        (("$x ", "^", " { 2 }$"), ("$x", "^", "{2}$")),
        ((r"$\mathbb ", "{ C }", "$"), (r"$\mathbb", "{C}", "$")),
    ],
)
def test_formula_labels_do_not_divide_document_math_context(
    block_contents: tuple[str, str, str],
    expected_contents: tuple[str, str, str],
) -> None:
    first = canonical_ocr_block(
        block_contents[0],
        index=3,
        bbox_2d=[10, 20, 30, 40],
    )
    formula = canonical_ocr_block(
        block_contents[1],
        index=8,
        label="formula",
        bbox_2d=[50, 60, 70, 80],
    )
    last = canonical_ocr_block(
        block_contents[2],
        index=13,
        bbox_2d=[90, 100, 110, 120],
    )

    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(block_contents),
            blocks=[[first], [formula, last]],
        )
    ).content

    blocks = result.copy_blocks()
    projected = (blocks[0][0], blocks[1][0], blocks[1][1])
    assert result.markdown == "".join(expected_contents)
    assert tuple(block["content"] for block in projected) == expected_contents
    assert tuple(block["label"] for block in projected) == (
        "text",
        "formula",
        "text",
    )
    assert tuple(block["index"] for block in projected) == (3, 8, 13)
    assert tuple(block["bbox_2d"] for block in projected) == (
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
    )
    assert "".join(block["content"] for block in projected) == result.markdown

    cursor = 0
    for block in projected:
        start = result.markdown.find(block["content"], cursor)
        assert start >= cursor
        cursor = start + len(block["content"])

    normalized_again = normalize_canonical_ocr_content(result)
    assert normalized_again.markdown == result.markdown
    assert normalized_again.copy_blocks() == blocks


def test_undelimited_formula_normalization_preserves_surrounding_prose() -> None:
    prefix = "Left  prose "
    formula = r"\mathbb { C } + x _ { 1 }"
    suffix = " right  prose"

    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula + suffix,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                    canonical_ocr_block(suffix),
                ]
            ],
        )
    ).content

    assert result.markdown == prefix + r"\mathbb{C} + x_{1}" + suffix
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == (
        prefix,
        r"\mathbb{C} + x_{1}",
        suffix,
    )


@pytest.mark.parametrize(
    ("first_label", "first", "second_label", "second", "expected"),
    [
        ("text", "x ", "formula", "_ { 1 }", ("x", "_{1}")),
        ("text", r"\mathbb ", "formula", "{ C }", (r"\mathbb", "{C}")),
        ("formula", "x ", "text", "_ { 1 }", ("x", "_{1}")),
        ("formula", r"\mathbb ", "text", "{ C }", (r"\mathbb", "{C}")),
        ("text", "x _ ", "formula", "{ 1 }", ("x_", "{1}")),
        ("formula", "x _ ", "text", "{ 1 }", ("x_", "{1}")),
        ("text", "x _ { ", "formula", "1 }", ("x_{", "1}")),
        ("formula", "x _ { ", "text", "1 }", ("x_{", "1}")),
    ],
)
def test_undelimited_formula_context_crosses_only_structural_boundaries(
    first_label: OcrTextBlockLabel,
    first: str,
    second_label: OcrTextBlockLabel,
    second: str,
    expected: tuple[str, str],
) -> None:
    prefix = "Prose x _ y keeps  spaces. "
    suffix = " after  prose"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + first + second + suffix,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(first, label=first_label),
                    canonical_ocr_block(second, label=second_label),
                    canonical_ocr_block(suffix),
                ]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == prefix + "".join(expected) + suffix
    assert tuple(block["content"] for block in blocks) == (
        prefix,
        *expected,
        suffix,
    )
    normalized_again = normalize_canonical_ocr_content(result)
    assert normalized_again.markdown == result.markdown
    assert normalized_again.copy_blocks()[0] == blocks


def test_repeated_boundary_whitespace_has_exact_idempotent_ownership() -> None:
    source = ("x^ ", " 2")
    raw = CanonicalOcrContent(
        markdown="".join(source),
        blocks=[
            [
                canonical_ocr_block(source[0], label="formula"),
                canonical_ocr_block(source[1]),
            ]
        ],
    )

    normalization = normalize_canonical_ocr_content_with_projection(raw)
    result = normalization.content

    assert result.markdown == "x^2"
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == (
        "x^",
        "2",
    )
    assert normalization.source_boundary_projection == (0, 1, 2, 2, 2, 3)
    normalized_again = normalize_canonical_ocr_content(result)
    assert normalized_again.markdown == result.markdown
    assert normalized_again.copy_blocks() == result.copy_blocks()


@pytest.mark.parametrize("operator", ["^", "_"])
@pytest.mark.parametrize(
    ("labelled_parts", "expected_parts"),
    [
        ((("formula", "x "), ("text", "{operator} 2")), ("x", "{operator}2")),
        ((("text", "x "), ("formula", "{operator} 2")), ("x", "{operator}2")),
        (
            (
                ("text", "x "),
                ("formula", "{operator}"),
                ("text", " 2"),
            ),
            ("x", "{operator}", "2"),
        ),
    ],
)
def test_unbraced_script_context_crosses_mixed_label_boundaries(
    operator: str,
    labelled_parts: tuple[tuple[OcrTextBlockLabel, str], ...],
    expected_parts: tuple[str, ...],
) -> None:
    source = tuple(
        (label, value.format(operator=operator)) for label, value in labelled_parts
    )
    expected = tuple(value.format(operator=operator) for value in expected_parts)
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(value for _label, value in source),
            blocks=[
                [canonical_ocr_block(value, label=label) for label, value in source]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == f"x{operator}2"
    assert tuple(block["content"] for block in blocks) == expected
    assert "".join(block["content"] for block in blocks) == result.markdown
    normalized_again = normalize_canonical_ocr_content(result)
    assert normalized_again.markdown == result.markdown
    assert normalized_again.copy_blocks()[0] == blocks


def test_formula_span_preparation_does_not_rescan_text_command_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    formula_contents = tuple(f"v{index}" for index in range(80))
    markdown = r"\text { keep " + " ".join(formula_contents) + " }"
    balanced_scan_calls = 0
    original = normalization_module._find_balanced_brace_close

    def counted_balanced_scan(text: str, opening: int) -> int | None:
        nonlocal balanced_scan_calls
        balanced_scan_calls += 1
        return original(text, opening)

    monkeypatch.setattr(
        normalization_module,
        "_find_balanced_brace_close",
        counted_balanced_scan,
    )
    result = normalize_canonical_ocr_content(
        CanonicalOcrContent(
            markdown=markdown,
            blocks=[
                [
                    canonical_ocr_block(value, label="formula", index=index)
                    for index, value in enumerate(formula_contents)
                ]
            ],
        )
    )

    assert result.markdown == r"\text{ keep " + " ".join(formula_contents) + " }"
    assert balanced_scan_calls <= 3


def test_code_span_crossing_formula_labels_is_opaque_inside_explicit_math() -> None:
    source = ("$x _ { 1 } + `", "z _ { 2 }", "` + y _ { 3 }$")
    expected = ("$x_{1} + `", "z _ { 2 }", "` + y_{3}$")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_code_span_is_opaque_inside_undelimited_formula_math() -> None:
    prefix = "Before  prose "
    formula = r"`x _ { 1 }` + y _ { 2 }"
    suffix = " after  prose"
    expected_formula = r"`x _ { 1 }` + y_{2}"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula + suffix,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                    canonical_ocr_block(suffix),
                ]
            ],
        )
    ).content

    assert result.markdown == prefix + expected_formula + suffix
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == (
        prefix,
        expected_formula,
        suffix,
    )


def test_math_opener_inside_formula_closes_after_formula_boundary() -> None:
    source = ("a + $", "x _ { 1 }$ after  prose")
    expected = ("a + $", "x_{1}$ after  prose")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0], label="formula"),
                    canonical_ocr_block(source[1]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_code_opener_inside_formula_closes_after_formula_boundary() -> None:
    source = ("a _ { 1 } + `", "x _ { 2 }` after x _ y")
    expected = ("a_{1} + `", "x _ { 2 }` after x _ y")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0], label="formula"),
                    canonical_ocr_block(source[1]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_assumed_math_text_payload_owns_nested_code_and_math() -> None:
    prefix = "Before  prose "
    formula = (
        r"\text { keep x _ y and `z _ { 2 }` plus \(u _ { 3 }\) } "
        r"+ v _ { 4 }"
    )
    suffix = " after  prose"
    expected_formula = r"\text{ keep x _ y and `z _ { 2 }` plus \(u_{3}\) } + v_{4}"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula + suffix,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                    canonical_ocr_block(suffix),
                ]
            ],
        )
    ).content

    assert result.markdown == prefix + expected_formula + suffix
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == (
        prefix,
        expected_formula,
        suffix,
    )


def test_dollar_closer_inside_cross_label_code_is_opaque() -> None:
    source = ("$x + `", "$ _ { 9 }", "` + y _ { 1 }$")
    expected = ("$x + `", "$ _ { 9 }", "` + y_{1}$")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_slash_closer_inside_cross_label_code_is_opaque() -> None:
    source = (r"\(x + `", r"\) _ { 9 }", r"` + y _ { 1 }\)")
    expected = (r"\(x + `", r"\) _ { 9 }", r"` + y_{1}\)")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_brace_closer_inside_cross_label_code_is_opaque() -> None:
    source = (r"$\text { keep `", "} x _ y", r"` tail x _ y } + z _ { 1 }$")
    expected = (r"$\text{ keep `", "} x _ y", r"` tail x _ y } + z_{1}$")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


def test_formula_nested_in_text_mode_argument_remains_text_payload() -> None:
    source = (r"Before \text { keep x ", "_ { 1 }", " y } after  prose")
    expected = (r"Before \text{ keep x ", "_ { 1 }", " y } after  prose")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            (r"\text{ a \te", r"xt { keep x _ y", r" } b }"),
            (r"\text{ a \te", r"xt{ keep x _ y", r" } b }"),
        ),
        (
            (r"\text{ a \text", r" { keep x _ y", r" } b }"),
            (r"\text{ a \text", r"{ keep x _ y", r" } b }"),
        ),
        (
            (r"\text{ a \textbf", r" { keep x _ y", r" } b }"),
            (r"\text{ a \textbf", r"{ keep x _ y", r" } b }"),
        ),
    ],
)
def test_formula_starting_in_nested_text_command_prefix_remains_text_payload(
    source: tuple[str, str, str],
    expected: tuple[str, str, str],
) -> None:
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected


@pytest.mark.parametrize(
    ("prefix", "formula", "expected_formula"),
    [
        (
            r"\text{ a \text",
            r"bf { keep x _ y } b }",
            r"bf{ keep x _ y } b }",
        ),
        (
            r"\text{ a \em",
            r"ph { keep x _ y } b }",
            r"ph{ keep x _ y } b }",
        ),
    ],
)
def test_nested_text_prefix_formula_ending_after_outer_close_keeps_text_ownership(
    prefix: str,
    formula: str,
    expected_formula: str,
) -> None:
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                ]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == prefix + expected_formula
    assert tuple(block["content"] for block in blocks) == (
        prefix,
        expected_formula,
    )
    assert "".join(block["content"] for block in blocks) == result.markdown


def test_nested_text_prefix_formula_normalizes_math_after_outer_close() -> None:
    prefix = r"\text{ a \textbf"
    formula = r" { keep x _ y } b } + z _ { 1 }"
    expected_formula = r"{ keep x _ y } b } + z_{1}"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                ]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == prefix + expected_formula
    assert tuple(block["content"] for block in blocks) == (
        prefix,
        expected_formula,
    )
    assert "".join(block["content"] for block in blocks) == result.markdown


def test_formula_crossing_nested_text_close_retains_outer_text_owner() -> None:
    prefix = r"\text{ outer \textbf{ inner "
    formula = r"x _ y } outer _ text } + z _ { 1 }"
    expected_formula = r"x _ y } outer _ text } + z_{1}"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=prefix + formula,
            blocks=[
                [
                    canonical_ocr_block(prefix),
                    canonical_ocr_block(formula, label="formula"),
                ]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == prefix + expected_formula
    assert tuple(block["content"] for block in blocks) == (
        prefix,
        expected_formula,
    )
    assert "".join(block["content"] for block in blocks) == result.markdown


def test_formula_starting_after_text_close_is_not_owned_by_finished_argument() -> None:
    text = r"\text { keep x _ y }"
    formula = r" + z _ { 1 }"
    expected_formula = r" + z_{1}"
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown=text + formula,
            blocks=[
                [
                    canonical_ocr_block(text),
                    canonical_ocr_block(formula, label="formula"),
                ]
            ],
        )
    ).content

    blocks = result.copy_blocks()[0]
    assert result.markdown == text + expected_formula
    assert tuple(block["content"] for block in blocks) == (text, expected_formula)
    assert "".join(block["content"] for block in blocks) == result.markdown


def test_whitespace_formula_bridges_command_to_brace() -> None:
    source = (r"Before \mathbb", " ", "{ C } after")
    expected = (r"Before \mathbb", "", "{C} after")
    result = OcrParseResult(
        content=CanonicalOcrContent(
            markdown="".join(source),
            blocks=[
                [
                    canonical_ocr_block(source[0]),
                    canonical_ocr_block(source[1], label="formula"),
                    canonical_ocr_block(source[2]),
                ]
            ],
        )
    ).content

    assert result.markdown == "".join(expected)
    assert tuple(block["content"] for block in result.copy_blocks()[0]) == expected
    normalized_again = normalize_canonical_ocr_content(result)
    assert normalized_again.markdown == result.markdown
    assert normalized_again.copy_blocks() == result.copy_blocks()
