from __future__ import annotations

from doc_processing.layout.layout_region_types import MarkdownBlockSpan, TextSpanBounds
from doc_processing.layout.alignment.ordered_context import project_candidate_context
from doc_processing.layout.artifacts.pdf_line_index import normalize_geometry_match_text


def _block(text: str, *, start: int = 0) -> MarkdownBlockSpan:
    return MarkdownBlockSpan(
        block={
            "paper_id": "paper",
            "page_index": 0,
            "page_block_seq": 0,
            "block_index": 0,
            "global_block_index": 0,
            "label": "text",
            "native_label": "text",
            "bbox_2d": [0, 0, 1000, 1000],
            "polygon": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]],
            "content": text,
            "norm": normalize_geometry_match_text(text),
        },
        start=start,
        end=start + len(text),
    )


def test_projection_expands_core_to_complete_local_sentence() -> None:
    markdown = (
        "The selected result holds for every compact object. Unrelated next fact."
    )
    core_text = "result holds for every compact object"
    core_start = markdown.index(core_text)

    context = project_candidate_context(
        document_markdown=markdown,
        block_spans=[_block(markdown)],
        core_start=core_start,
        core_end=core_start + len(core_text),
        pdf_text=core_text,
    )

    assert context.envelope == TextSpanBounds(0, markdown.index(" Unrelated"))
    assert context.envelope_kind == "containing_sentence"


def test_projection_rejects_oversized_sentence() -> None:
    core_text = "selected result"
    oversized_tail = " ".join(f"extra{index}" for index in range(80))
    markdown = f"The {core_text} {oversized_tail}."
    core_start = markdown.index(core_text)

    context = project_candidate_context(
        document_markdown=markdown,
        block_spans=[_block(markdown)],
        core_start=core_start,
        core_end=core_start + len(core_text),
        pdf_text=core_text,
    )

    assert context.envelope == context.core
    assert context.envelope_kind == "core"


def test_projection_allows_useful_sentence_growth() -> None:
    markdown = "The selected result is valid for every object in this category."
    core_text = "selected result"
    core_start = markdown.index(core_text)

    context = project_candidate_context(
        document_markdown=markdown,
        block_spans=[_block(markdown)],
        core_start=core_start,
        core_end=core_start + len(core_text),
        pdf_text=core_text,
    )

    assert context.envelope == TextSpanBounds(0, len(markdown))
    assert context.envelope_kind == "containing_sentence"


def test_projection_prefers_complete_formula_environment() -> None:
    markdown = "Before. $$ f(x) = x + 1 $$ After."
    core_text = "f(x) = x"
    core_start = markdown.index(core_text)

    context = project_candidate_context(
        document_markdown=markdown,
        block_spans=[_block(markdown)],
        core_start=core_start,
        core_end=core_start + len(core_text),
        pdf_text=core_text,
    )

    assert (
        markdown[context.envelope.start : context.envelope.end] == "$$ f(x) = x + 1 $$"
    )
    assert context.envelope_kind == "formula_environment"


def test_prepared_projection_reuses_structure_and_rendered_envelopes(
    monkeypatch,
) -> None:
    from unittest.mock import Mock
    from doc_processing.layout.alignment import ordered_context

    markdown = "The selected result is valid. A separate sentence follows."
    block = _block(markdown)
    projection = ordered_context.PreparedContextProjection(markdown)
    sentence_spans = Mock(wraps=ordered_context._sentence_spans)
    formula_spans = Mock(wraps=ordered_context._formula_spans)
    prepare_tokens = Mock(wraps=ordered_context.RenderedAlignmentTokens.from_text)
    monkeypatch.setattr(ordered_context, "_sentence_spans", sentence_spans)
    monkeypatch.setattr(ordered_context, "_formula_spans", formula_spans)
    monkeypatch.setattr(
        ordered_context.RenderedAlignmentTokens, "from_text", prepare_tokens
    )
    results = [
        projection.project(
            block_spans=[block], core_start=4, core_end=19, pdf_text="selected result"
        )
        for _ in range(12)
    ]
    assert all(result == results[0] for result in results)
    assert results[0].envelope == TextSpanBounds(0, 29)
    assert sentence_spans.call_count == formula_spans.call_count == 1
    assert prepare_tokens.call_count == 3


def test_prepared_projection_preserves_candidates_across_overlapping_windows() -> None:
    from doc_processing.layout.alignment.ordered_context import (
        PreparedContextProjection,
    )

    texts = [
        "First. $$ x = y + 1 $$ Last.",
        "Before. The selected result is useful. After.",
    ]
    markdown = "\n".join(texts)
    blocks = [_block(texts[0]), _block(texts[1], start=len(texts[0]) + 1)]
    projection = PreparedContextProjection(markdown)
    for core_text in ("x = y", "selected result", "First", "Last"):
        start = markdown.index(core_text)
        for window in (
            blocks,
            [block for block in blocks if block.start <= start < block.end],
        ):
            args = dict(
                block_spans=window,
                core_start=start,
                core_end=start + len(core_text),
                pdf_text=core_text,
            )
            assert projection.project(**args) == project_candidate_context(
                document_markdown=markdown, **args
            )
    result = projection.project(
        block_spans=blocks,
        core_start=blocks[0].end - 2,
        core_end=blocks[1].start + 2,
        pdf_text="t Be",
    )
    assert result.envelope == result.core
