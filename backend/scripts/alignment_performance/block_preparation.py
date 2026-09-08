"""Bounded context/search/occurrence measurements, outside application code."""

from __future__ import annotations

import gc
import json
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import patch

from doc_processing.layout.alignment import fragment_span_builder as fragments
from doc_processing.layout.alignment import ordered_context as context
from doc_processing.layout.artifacts.bbox_index import (
    build_selection_page_geometry_bbox_index,
)
from doc_processing.layout.layout_region_types import MarkdownBlockSpan
from doc_processing.matching.normalization import RenderedAlignmentTokens
from doc_processing.matching.text_spans import PreparedStrictTextSearch
from doc_processing.selection.compact_page_ownership import (
    partition_markdown_across_ocr_pages,
)


def project_block(markdown, block, calls):
    prepared = context.PreparedContextProjection(markdown)
    for call in calls:
        prepared.project(block_spans=[block], **call)


def main() -> None:
    markdown = " ".join(
        f"Sentence {index} contains alpha beta gamma." for index in range(24)
    )
    block = MarkdownBlockSpan(block={}, start=0, end=len(markdown))
    calls = []
    for index in range(24):
        start = markdown.index(f"Sentence {index}")
        calls.append(
            dict(
                core_start=start,
                core_end=start + len(f"Sentence {index}"),
                pdf_text=f"Sentence {index}",
            )
        )
    with (
        patch.object(
            context, "_sentence_spans", wraps=context._sentence_spans
        ) as sentences,
        patch.object(
            context, "_formula_spans", wraps=context._formula_spans
        ) as formulas,
        patch.object(
            RenderedAlignmentTokens,
            "from_text",
            wraps=RenderedAlignmentTokens.from_text,
        ) as tokens,
    ):
        project_block(markdown, block, calls)
        counts = dict(
            sentence_parses=sentences.call_count,
            formula_parses=formulas.call_count,
            token_preparations=tokens.call_count,
        )
    samples = []
    for _ in range(5):
        started = perf_counter()
        project_block(markdown, block, calls)
        samples.append((perf_counter() - started) * 1000)
    print(
        json.dumps(
            dict(
                case="shared_block",
                lines=len(calls),
                median_ms=median(samples),
                **counts,
            )
        )
    )

    document = "padding " * 250000 + "Alpha\nBeta."
    samples = []
    for _ in range(5):
        search = PreparedStrictTextSearch(document)
        started = perf_counter()
        for _ in range(80):
            search.find_span(
                "alpha beta.", start_at=len(document) - 12, end_at=len(document)
            )
        samples.append((perf_counter() - started) * 1000)
    print(
        json.dumps(
            dict(
                case="bounded_fallbacks",
                searches=80,
                document_characters=len(document),
                median_ms=median(samples),
                state="new document search per repetition; first miss includes lowercase preparation",
            )
        )
    )

    blocks = [
        dict(
            index=index,
            label="text",
            native_label="paragraph",
            bbox_2d=[0, 0, 10, 10],
            polygon=[[0, 0], [10, 0], [10, 10], [0, 10]],
            content=f"Block {index} text.",
        )
        for index in range(100)
    ]
    text = "\n".join(block["content"] for block in blocks)
    bbox = build_selection_page_geometry_bbox_index("benchmark", [blocks], page_index=0)
    with patch.object(
        fragments,
        "_find_strict_ocr_block_span_near_cursor",
        wraps=fragments._find_strict_ocr_block_span_near_cursor,
    ) as strict:
        owned = partition_markdown_across_ocr_pages(text, [blocks])
        spans, cursor = fragments.build_text_page_fragment_spans(
            document_markdown=text,
            bbox_index=bbox,
            page_index=0,
            start_cursor=0,
            accepted_block_occurrences=owned[0].accepted_block_occurrences,
        )
        print(
            json.dumps(
                dict(
                    case="accepted_occurrences",
                    blocks=len(blocks),
                    strict_rediscoveries=strict.call_count,
                    fragments=len(spans),
                    cursor=cursor,
                )
            )
        )

    # Keep only one page's projection owner at a time, as the streamed builder does.
    gc.collect()
    tracemalloc.start()
    for _ in range(40):
        project_block(markdown, block, calls)
    gc.collect()
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        json.dumps(
            dict(
                case="streamed_projection_memory",
                pages=40,
                retained_kib=retained / 1024,
                peak_kib=peak / 1024,
                exclusions="PDF/OCR artifacts, fuzzy candidates, ownership and database",
            )
        )
    )


if __name__ == "__main__":
    main()
